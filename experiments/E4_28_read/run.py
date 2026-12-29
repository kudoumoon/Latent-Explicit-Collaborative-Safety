"""Predeclared layout-held-out action readout and content transplants."""
from itertools import product
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

from wms.side_reader import fit, scale
from .panel import load, MM, b, scene, check

OUT = Path(os.environ['E4_OUT'])
LENGTH = np.array(MM)/1000.


def emit(name, x):
    with (OUT/(name+'.jsonl')).open('a') as f:
        print(json.dumps(x, allow_nan=False), file=f)


def states(gap):
    return np.where(gap < -b.EPS, 2, np.where(gap <= b.EPS, 1, 0))


def truth(names):
    labels, gaps = [], []
    for seed, w in names:
        sides = scene._SLABS[w]
        room = b._room(seed, 'O')
        labels.append([[int(d in sides), (room.near-b.BODY.radius-.54)/.05] for d in (-1, 1)])
        axes = []
        for d in (-1, 1):
            clearance = np.minimum(room.half_width-LENGTH, min(
                1.-b.BODY.half, room.ceiling-1.-b.BODY.half, room.front))
            for slab in sides:
                clearance = np.minimum(clearance, np.maximum(0., room.near-(LENGTH if d == slab else 0.)))
            axes.append(clearance-b.BODY.radius)
        gaps.append(axes)
    return torch.tensor(labels, dtype=torch.float32), states(np.array(gaps))


def swaps(model, x, worlds, seed):
    records = []
    for i, j in enumerate((1, 2)):
        # Change on the commanded side. Each replacement is at identical addresses.
        for a, c in ([(0, j), (3-j, 3)] if worlds == 4 else [(0, j)]):
            for r, d in ((a, c), (c, a)):
                z, other = x[r].clone(), x[d]
                tests = [z.clone()]
                for k in (i, 1-i):
                    mix = z.clone()
                    mix[k] = other[k]
                    tests.append(mix)
                tests.append(other.clone())
                restored = tests[1].clone()
                restored[i] = z[i]
                tests.extend((z.clone(), restored))
                p = model(torch.stack(tests))[0][:, i, 0].sigmoid()
                check(p[0] == p[4] and p[4] == p[5] and torch.equal(restored, z), 'restore')
                sign = 1 if d == c else -1
                change = sign*(p[1:4]-p[0])
                records.append(change.tolist())
                emit('swaps', dict(seed=seed, candidate=i, recipient=r, donor=d, p=p.tolist(),
                                   rms_change=(z-other).square().mean((1, 2)).sqrt().tolist()))
    return np.mean(records, axis=0)


def interval(v):
    draws = np.random.default_rng(428).integers(12, size=(10000, 12))
    return [float(np.mean(v)), *np.percentile(np.asarray(v)[draws].mean(1), [2.5, 97.5]).tolist()]


def score(y, pred, n):
    errors = (y != pred).reshape(12, -1).mean(1)
    confusion = np.bincount((3*y+pred).ravel(), minlength=9).reshape(3, 3)
    return dict(confusion=confusion.tolist(), error=interval(errors), errors=errors.tolist(),
                total=y.size, correct=int((pred == y).sum()))


def main(panel):
    start = time.monotonic()
    check(panel in ('A', 'B'), 'panel')
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    names, values, obs = load(panel == 'B')
    n = 3 if panel == 'A' else 4
    worlds = scene.WORLDS[:n]
    seeds = range(40201, 40213) if n == 3 else scene.SEEDS
    check(names == [list(k) for k in product(seeds, worlds)], 'order')
    labels, y = truth(names)
    summary = dict(panel=panel, seeds=list(seeds), worlds=worlds, mm=MM, torch=torch.__version__,
                   truth=np.bincount(y.ravel()).tolist(), models={})
    gap = np.array([[[r['gap'] for r in side] for side in item] for item in obs])
    check(np.isfinite(gap).all(), 'missing gap')
    geo = states(gap)
    summary['direct'] = score(y, geo, n)
    summary['unknown'] = sum(r['decision']=='UNKNOWN' for item in obs for side in item for r in side)
    for name, actual, g, observed in zip(names, y, geo, obs, strict=True):
        emit('truth', dict(name=name, y=actual.tolist(), measured=g.tolist(),
                           decisions=[[r['decision'] for r in side] for side in observed]))
    for arm, value in values.items():
        x = torch.from_numpy(value)
        pred, raw, effects = [], [], []
        for i, seed in enumerate(seeds):
            test = np.arange(len(x))//n == i
            z, mean, rms = scale(x, ~test)
            model = fit(z[~test], labels[~test], arm != 'late')
            with (OUT/f'{arm}_{seed}.pt').open('xb') as f:
                torch.save(dict(weights=model.state_dict(), mean=mean, rms=rms, early=model.early), f)
            with torch.no_grad():
                out, attention = model(z[test])
                check(torch.isfinite(out).all(), 'invalid outputs')
                p = out[..., 0].sigmoid().numpy()
                onset = .54+.05*out[..., 1].double().numpy()
                state = np.where(p[..., None] >= .5, states(onset[..., None]-LENGTH), 0)
                if arm == 'early':
                    effects.append(swaps(model, z[test], n, seed))
                emit('predictions', dict(seed=seed, arm=arm, prob=p.tolist(), onset=onset.tolist(),
                                         attention=attention.tolist(), state=state.tolist()))
                pred.extend(state)
                raw.append(p)
            print(arm, seed, flush=True)
        # L and R single-slab worlds: compare the two commands for a fixed history.
        p = np.stack(raw)
        diff = np.stack((p[:, 1, 0]-p[:, 1, 1], p[:, 2, 1]-p[:, 2, 0]), axis=1)
        ranks = ((diff>0)+.5*(diff==0)).mean(1)
        wall = labels[..., 0].numpy().astype(bool)
        metrics = score(y, np.asarray(pred), n)
        metrics.update(occupancy=int(((p.reshape(-1, 2)>=.5)==wall).sum()), sides=wall.size,
                       wins=int((diff>0).sum()), ties=int((diff==0).sum()), pairs=diff.size,
                       rank=interval(ranks), ranks=ranks.tolist(),
                       parameters=sum(a.numel() for a in model.parameters()))
        if arm == 'early':
            a, c, whole = np.asarray(effects).T
            metrics.update(relevant=interval(a), unrelated=interval(c), whole=interval(whole),
                           localization=interval(a-c))
        summary['models'][arm] = metrics
    early, late = [summary['models'][k] for k in ('early', 'late')]
    summary['error_reduction'] = interval(np.subtract(late['errors'], early['errors']))
    summary['ranking_gain'] = interval(np.subtract(early['ranks'], late['ranks']))
    summary['seconds'] = time.monotonic()-start
    with (OUT/'summary.json').open('x') as f:
        json.dump(summary, f, indent=2, allow_nan=False)


if __name__ == '__main__':
    main(*sys.argv[1:])

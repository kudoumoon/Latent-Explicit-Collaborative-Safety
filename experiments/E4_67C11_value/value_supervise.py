"""C11-B1: cross-fitted per-address risk reduction on the 61 training scenes."""
import csv
import json
from pathlib import Path
import sys

import numpy as np
from scipy.special import expit

from experiments.E4_67C10_evidence.separability import read, records
from experiments.E4_67C10_evidence.specificity import registered
from wms.safemove import require
from wms.smb import Development
from .intake import digest, dump
from .physical_value import (allowed, alternatives, collect, current, estimate, fixed,
                             PENALTY, SLOTS, CELLS)
from .risk_train import supervision
from .ray_extract import PINS
from .vote_audit import archive, read_votes, types
from .margins import marginal

TRAIN = 231


def training_geometry(prep, dirs):
    """Trust numerical ledgers only. Open just training actions and last histograms."""
    with Path('docs/goal/E4_67C9/A/runs.csv').open() as f:
        pins = {r['task']: r['evidence_sha256'] for r in csv.DictReader(f)}
    require(len(dirs) == 3 and digest(prep/'done.json') == PINS['prep1'], 'C9 dispatch')
    meta = json.loads((prep/'done.json').read_bytes())
    require(digest(prep/'private.json') == meta['mapping'], 'training order')
    rows = {}
    for i, folder in enumerate(dirs):
        require((folder/'exit').read_text().strip() == '0'
                and digest(folder/'done.json') == pins[f'c927geo{i}a'], 'C9 geometry')
        ledger = json.loads((folder/'done.json').read_bytes())
        require(ledger['source'] == meta['geo'], 'C9 source')
        for key, sha in ledger['records'].items():
            require(key not in rows, 'ambiguous row')
            rows[key] = (folder/(key+'.npz'), sha)
    require(set(rows) == {f'{i:03d}' for i in range(321)}, 'ledger coverage')
    result = dict(actions=[], last=[])
    for i in range(TRAIN):
        p, sha = rows[f'{i:03d}']
        require(digest(p) == sha, 'C9 physical row')
        with np.load(p, allow_pickle=False) as z:
            for k in result:
                result[k].append(z[k])
    return {k: np.stack(v) for k, v in result.items()}


def crossfit(x, y, fold):
    logit = np.empty_like(y, dtype=float)
    models, audit = {}, []
    for i in range(5):
        test = fold == i
        model, a = estimate(x[~test], y[~test])
        logit[test] = model.logit(x[test])
        models[i] = model
        audit.append(a)
    model, all_stats = estimate(x, y)
    live = y >= 0
    err = expit(logit)-y
    stats = dict(brier=float(np.mean(err[live]**2)),
                 block_brier=float(np.mean(err[y == 1]**2)),
                 free_brier=float(np.mean(err[y == 0]**2)), folds=audit, final=all_stats)
    return logit, models, model, stats


def describe(v, scenes):
    use = allowed()
    panel = v[:, use]
    require(np.isfinite(panel).all() and np.max(abs(v[:, np.arange(12), fixed()[:, -1] % CELLS]))
            <= 1e-12, 'marginal ledger')
    upper = np.where(use, v, -np.inf).max(-1)
    active = upper.max(1) > 1e-12
    return dict(n=int(panel.size), positive=int((panel > 0).sum()),
                negative=int((panel < 0).sum()), zero=int((panel == 0).sum()),
                scenes_above_1e_12=len(np.unique(scenes[active])), histories_above_1e_12=int(active.sum()),
                slots_with_gain=int((upper > 0).sum()), mean=float(panel.mean()),
                rms=float(np.mean(panel**2)**.5),
                slot_best_quantiles=np.quantile(upper, [0., .5, .9, .99, 1.]).tolist())


def supervise_one(data, model, row, score, labels, lengths):
    ref = expit(score)
    terms = np.zeros((2, SLOTS, CELLS))
    use = allowed()
    for t in range(SLOTS):
        p = alternatives(data, model, score[0], t)
        terms[:, t, use[t]] = marginal(labels, ref, p[use[t]], lengths)
        # Independent full re-aggregation for the first admissible replacement.
        grid = fixed()
        j = np.flatnonzero(use[t])[0]
        grid[t, -1] = t*CELLS+j
        alt_x = np.concatenate([row, collect(data, grid)], axis=1)
        require(np.allclose(model.predict(alt_x), p[j], rtol=0, atol=1e-12), 'replacement algebra')
    return terms


def main(out, root, prep, votes, pin, dirs, parts):
    require(len(parts) == 3, 'C10-D partitions')
    parts_sha = [registered(p, 'D', f'cx27part{i}') for i, p in enumerate(parts)]
    ledger = records(parts)
    pins = archive(votes, pin)
    geo = training_geometry(prep, dirs)
    banks, active = [], []
    for i in range(TRAIN):
        key = f'{i:03d}'
        data = read_votes(votes, key, pins)
        require(np.array_equal(data['actions'], geo['actions'][i])
                and np.array_equal(data['actions'], read(ledger[key], key, 'blind')['actions_m']),
                'vote order')
        legacy = read(ledger[key], key, 'targets')['one'].reshape(34, -1) > 0
        masks = types(data, slice(None))
        diff = np.argwhere(legacy != masks['legacy'])
        if len(diff):
            dump(out/'conflict.json', dict(index=key, locations=diff.tolist()))
            raise ValueError('C10-D training grid mismatch')
        active.append(np.unpackbits(data['hit'], axis=0, count=34).any(axis=(0, 2)))
        banks.append(collect(data, fixed()))
    y, groups, fold = supervision(root, prep, geo['actions'])
    trials = json.loads((prep/'private.json').read_bytes())
    roster = {r['trial']: r['scene'] for r in Development(root, split='train').roster('counterfactual')}
    scenes = np.array([roster[trials[f'{i:03d}']['trial']] for i in range(TRAIN)])
    base = current(geo)[:TRAIN]
    require(np.array_equal(np.sort(groups.ravel()), np.arange(TRAIN)) and len(y) == TRAIN
            and np.all(base[groups] == base[groups[:, :1]]) and np.all(fold[groups] == fold[groups[:, :1]])
            and np.all(scenes[groups] == scenes[groups[:, :1]]), 'triad and current controls')
    x = np.concatenate([base, np.stack(banks)], axis=-1)
    now, _, last_model, current_audit = crossfit(base, y, fold)
    score, models, reader, audit = crossfit(x, y, fold)
    require(np.all(now[groups] == now[groups[:, :1]]), 'history contamination')
    targets = np.empty((TRAIN, 2, SLOTS, CELLS))
    for members in groups:
        for order in range(3):
            rotated = np.roll(members, -order)
            i = rotated[0]
            data = read_votes(votes, f'{i:03d}', pins)
            lengths = np.linalg.norm(data['actions'], axis=-1)
            targets[i] = supervise_one(data, models[fold[i]], base[i], score[rotated], y[rotated], lengths)
        print('held scene fold', int(fold[i]), flush=True)
    b, d = targets.transpose(1, 0, 2, 3)
    active = np.stack(active).reshape(TRAIN, SLOTS, CELLS)
    subset = {}
    for name, mask in [('some_sweep', active), ('no_sweep', ~active)]:
        mask = mask & allowed()
        gain = mask & (b+d > 1e-12)
        subset[name] = dict(n=int(mask.sum()), positive=int(gain.sum()),
                            gain_scenes=len(np.unique(scenes[gain.any((1, 2))])))
    report = dict(scenes=61, groups=len(groups), histories=TRAIN, penalty=PENALTY,
                  current=current_audit, physical=audit, sweep=subset,
                  marginal={k: describe(v, scenes) for k, v in (
                      ('brier', b), ('interaction', d), ('sum', b+d))})
    def packed(model):
        return np.r_[model.intercept, model.beta]
    with (out/'target.npz').open('xb') as f:
        np.savez(f, values=targets, allowed=allowed(), base=fixed())
    with (out/'reader.npz').open('xb') as f:
        np.savez(f, reader=packed(reader), current=packed(last_model))
    with (out/'audit.npz').open('xb') as f:
        np.savez(f, fold=fold, groups=groups, logit=score, now=now, y=y,
                 readers=np.stack([packed(models[j]) for j in range(5)]))
    dump(out/'done.json', dict(votes=pin, prep=digest(prep/'done.json'), parts=parts_sha,
                               geometry=[digest(p/'done.json') for p in dirs],
                               targets=digest(out/'target.npz'), reader=digest(out/'reader.npz'),
                               audit=digest(out/'audit.npz'), summary=dump(out/'summary.json', report)))


if __name__ == '__main__':
    out, root, prep, votes, pin, *dirs = sys.argv[1:]
    main(Path(out), Path(root), Path(prep), Path(votes), pin,
         list(map(Path, dirs[:3])), list(map(Path, dirs[3:])))

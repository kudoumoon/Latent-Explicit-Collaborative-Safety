"""C11-B3. Training-only opportunity audit. No learned proposal sees peers."""
import json
from pathlib import Path
import sys

import numpy as np
from scipy.special import expit

from wms.safemove import require
from wms.smb import Development
from . import offset
from .intake import digest, dump
from .physical_value import current, estimate, CELLS, SLOTS
from .ray_extract import PINS, _npz
from .unique import counts, census
from .value_supervise import TRAIN, training_geometry
from .vote_audit import archive, read_votes


def shifted(x, groups, step):
    z = np.empty_like(x)
    z[groups] = x[np.roll(groups, -step, axis=1)]
    return z


def support(x, y, now, groups, scenes, lengths):
    s = x.any(-1)
    b = y == 1
    f = y == 0
    miss = b & (now < 0.)
    e = (expit(now) - y)**2

    def report(active, control):
        return dict(n=int(active.sum()), only_block=int((active & s & ~control).sum()),
                    only_free=int((active & ~s & control).sum()),
                    both=int((active & s & control).sum()),
                    neither=int((active & ~s & ~control).sum()))
    pair = np.stack([shifted(f, groups, j) for j in (1, 2)])
    other = np.stack([shifted(s, groups, j) for j in (1, 2)])
    same = np.isclose(lengths[:, None, :], lengths[:, :, None], rtol=1e-9, atol=1e-9)
    i, a, c = np.nonzero(same & b[:, :, None] & f[:, None])
    sb, sf = s[i, a], s[i, c]
    return dict(block=int((b & s).sum()), free=int((f & s).sum()),
                miss=int(miss.sum()), supported_miss=int((miss & s).sum()),
                miss_scenes=len(np.unique(scenes[miss.any(1)])),
                supported_miss_scenes=len(np.unique(scenes[(miss & s).any(1)])),
                brier_gain_ceiling=float(e[(y >= 0) & s].sum()/(y >= 0).sum()),
                cross_history=report(b & pair, other),
                within_history=dict(n=len(i), only_block=int((sb & ~sf).sum()),
                                    only_free=int((~sb & sf).sum()), both=int((sb & sf).sum()),
                                    neither=int((~sb & ~sf).sum())))


def losses(logit, y, ref, scenes):
    e = (expit(logit)-y)**2
    live = y >= 0
    d = e-(expit(ref)-y)**2
    rows = np.array([[z[scenes == scene][live[scenes == scene]].mean() for z in (e, d)]
                     for scene in np.unique(scenes)])
    leave = (rows[:, 1].sum()-rows[:, 1])/(len(rows)-1)
    return dict(brier=float(e[live].mean()), scene_brier=float(rows[:, 0].mean()),
                scene_delta=float(rows[:, 1].mean()), leave=[float(leave.min()), float(leave.max())],
                by_label={str(k): dict(n=int((y == k).sum()),
                                      alarm=int((logit[y == k] >= 0).sum()),
                                      gain=int(((logit >= 0) & (ref < 0) & (y == k)).sum()),
                                      lost=int(((logit < 0) & (ref >= 0) & (y == k)).sum()),
                                      brier=float(e[y == k].mean())) for k in (0, 1)})


def evaluate(base, x, y, fold, now):
    pred = {k: np.empty_like(now) for k in x}
    audit = []
    betas = []
    for j in range(5):
        hold = fold == j
        model, stats = estimate(base[~hold], y[~hold])
        intercept = model.logit(base)
        require(np.allclose(intercept[hold], now[hold], rtol=0, atol=1e-12), 'B1 offset')
        valid = (y >= 0) & (~hold)[:, None]
        models = {}
        for k, v in x.items():
            beta, stats[k] = offset.fit(v[valid], y[valid], intercept[valid])
            models[k] = beta
            delta = v[hold] @ beta
            require(not delta[~v[hold].any(-1)].any(), 'unsupported increment')
            pred[k][hold] = now[hold]+delta
        audit.append(stats)
        betas.append(models)
    return pred, audit, {k: np.stack([m[k] for m in betas]) for k in x}


def main(out, root, prep, votes, source, pin, dirs):
    require((source/'exit').read_text().strip() == '0' and digest(source/'done.json') == pin,
            'B1 seal')
    src = json.loads((source/'done.json').read_bytes())
    require(src['prep'] == PINS['prep1'] and src['geometry'] ==
            [digest(p/'done.json') for p in dirs], 'B1 chain')
    b = _npz(source/'audit.npz', src['audit'], ('fold', 'groups', 'logit', 'now', 'y', 'readers'))
    groups, fold, y, now = (b[k] for k in ('groups', 'fold', 'y', 'now'))
    geo = training_geometry(prep, dirs)
    a = geo['actions']
    mapping = json.loads((prep/'private.json').read_bytes())
    ids = [f'{i:03d}' for i in range(TRAIN)]
    roster = {r['trial']: r for r in Development(root, split='train').roster('counterfactual')}
    rows = [roster[mapping[k]['trial']] for k in ids]
    scenes = np.array([r['scene'] for r in rows])
    require(len(np.unique(scenes)) == 61 and all(len(set(fold[scenes == s])) == 1
            for s in scenes) and all(len({rows[t]['group'] for t in g}) == 1 for g in groups)
            and (y == 0).sum() == 7036 and (y == 1).sum() == 481 and len(rows) == 231, 'census')
    mask, live, valid = census(prep, ids, groups, a)
    ledger = archive(votes, src['votes'])
    selectors = dict(unique=mask, full=valid, peer1=shifted(mask, groups, 1),
                     peer2=shifted(mask, groups, 2))
    features = {k: [] for k in selectors}
    for i, key in enumerate(ids):
        v = read_votes(votes, key, ledger)
        require(np.array_equal(a[i], v['actions']) and np.array_equal(valid[i], v['valid']),
                'B0 order')
        for k, m in selectors.items():
            z = counts(v, np.flatnonzero(m[i]))
            require(not z[(a[i] == 0).all(1)].any(), 'stop')
            features[k].append(z)
        if (i+1) % 21 == 0:
            print('B3', i+1, flush=True)
    x = {k: np.stack(v) for k, v in features.items()}
    require(all((v <= x['full']).all() for v in x.values()), 'address subset')
    x['binary'] = x['unique'].any(-1, keepdims=True).astype(np.float64)
    pred, audit, models = evaluate(current(geo), x, y, fold, now)
    pred['current'] = now
    slots = mask.reshape(TRAIN, SLOTS, CELLS).any(-1)
    summary = dict(n=int(mask.size), eligible=int(live.sum()), foreground=int(mask.sum()),
                   slots=int(slots.sum()), histories=int(slots.any(1).sum()),
                   scenes=len(np.unique(scenes[slots.any(1)])),
                   covered_slot_histogram=np.bincount(slots.sum(1), minlength=13).tolist(),
                   support={k: support(v, y, now, groups, scenes, np.linalg.norm(a, axis=2))
                            for k, v in x.items() if k != 'binary'},
                   scores={k: losses(v, y, now, scenes) for k, v in pred.items()})
    with (out/'labels.npz').open('xb') as f:
        np.savez_compressed(f, foreground=mask, eligible=live)
    with (out/'evidence.npz').open('xb') as f:
        np.savez_compressed(f, y=y, groups=groups, fold=fold, scenes=np.unique(scenes, return_inverse=True)[1],
                            actions=a, **pred, **{'count_'+k: v for k, v in x.items()},
                            **{'beta_'+k: v for k, v in models.items()})
    dump(out/'done.json', dict(source=pin, votes=src['votes'], prep=src['prep'],
                               summary=dump(out/'summary.json', summary),
                               fit=dump(out/'fit.json', audit), labels=digest(out/'labels.npz'),
                               evidence=digest(out/'evidence.npz')))


if __name__ == '__main__':
    out, root, prep, votes, source, pin, *dirs = sys.argv[1:]
    main(Path(out), Path(root), Path(prep), Path(votes), Path(source), pin, list(map(Path, dirs)))

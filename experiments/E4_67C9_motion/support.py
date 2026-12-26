"""Verify the coverage and rank of per-track motion discrepancies. No HY access."""
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np

from wms.safemove import require
from .tracks import aggregate
from .basis import remainder
from .fit import ledger, supervise, load
from .physical import verify_input
from .prepare import sha, save
from .residual import scene_folds, train_offset
from wms.smb import Development


def valid_sources(tr):
    return np.any(tr['sites'] > 0, axis=(1, 2, 3))


def confidence(matrix):
    if len(matrix) == 0:
        return dict(rank=0, singular=[], full=False)
    v = np.linalg.svd(matrix, compute_uv=False)
    rank = int(np.linalg.matrix_rank(matrix))
    return dict(rank=rank, singular=v.tolist(), full=(rank == len(matrix)))


def variation(d, a):
    """Use four known scale bands only in the retrospective control audit."""
    if not len(d):
        return dict(equal_rank=0, total=0., equal_energy=0., orthogonal=0.)
    mag = np.linalg.norm(a, axis=1)
    step = np.rint(4*mag/mag.max()).astype(int)
    require(np.allclose(mag, step*mag.max()/4, rtol=0, atol=1e-10), 'plan scale')
    centered = d.copy()
    for s in (1, 2, 3, 4):
        ix = step == s
        part = d[:, ix]
        delta = part-part[:, :1]
        centered[:, ix] = delta-delta.mean(axis=1, keepdims=True)
    e = remainder(d, np.repeat(a[None, :, :], len(d), axis=0))
    return dict(equal_rank=int(np.linalg.matrix_rank(centered[:, step > 0])),
                total=float((d[:, step > 0]**2).sum()),
                equal_energy=float((centered[:, step > 0]**2).sum()),
                orthogonal=float((e**2).sum()))


def verify(data, prep, fit_a, out, physical, tracks):
    require(len(physical) == len(tracks) == 3, 'partition')
    info = verify_input(prep)
    base = ledger(physical, info['geo'])
    paths = ledger(tracks, info['geo'])
    for a, b in zip(physical, tracks):
        m = json.loads((b/'done.json').read_bytes())
        require(m['physical'] == sha(a/'done.json') and
                m['records'].keys() == json.loads((a/'done.json').read_bytes())['records'].keys(),
                'shard alignment')
    require((fit_a/'exit').read_text().strip() == '0', 'base fit failed')
    f = json.loads((fit_a/'done.json').read_text())
    require(f['source'] == info and f['stage'] == 'A'
            and f['inputs'] == [sha(a/'done.json') for a in physical]
            and f['scores'] == sha(fit_a/'scores.npz'), 'frozen fit')
    geo = load(base, exclude=('sites',))
    y = supervise(data, prep, geo['actions'])
    roster = json.loads((prep/'private.json').read_bytes())
    rows = Development(data, split='train').roster('counterfactual')
    lookup = {x['trial']: x['scene'] for x in rows}
    scenes = [lookup[roster[f'{i:03d}']['trial']] for i in range(len(y))]
    fold = scene_folds(scenes)
    require(len(set(scenes)) == 61 and all(not set(np.array(scenes)[fold == k]).intersection(
            np.array(scenes)[fold != k]) for k in range(5)), 'fold overlap')
    reports, cases = {}, {}
    for split, start, end in (('train', 0, 231), ('dev', 231, 321)):
        cnt = Counter()
        for j in range(start, end):
            i = f'{j:03d}'
            require(roster[i]['split'] == split, 'partition alignment')
            with np.load(paths[i], allow_pickle=False) as file:
                tr = dict(file)
            a = geo['actions'][j]
            require(a.shape == (34, 3) and np.array_equal(np.lexsort((a[:, 0], a[:, 2])),
                                                           np.arange(34)), 'canonical order')
            for name, values in aggregate(tr).items():
                require(np.array_equal(values, geo[name][j], equal_nan=True), 'aggregate')
            keep = valid_sources(tr)
            diff = (tr['accel']-tr['velocity'])[keep]
            moving = np.linalg.norm(a, axis=1) > 0
            result = confidence(diff[:, moving])
            rank = result['rank']
            result['variation'] = v = variation(diff, a)
            cnt.update(equal_nonzero=int(v['equal_rank'] > 0), equal_multi=int(v['equal_rank'] > 1),
                       energy=v['total'], centered=v['equal_energy'], orthogonal=v['orthogonal'])
            cnt.update(histories=1, tracks=len(keep), available_tracks=int(keep.sum()),
                       tracked=int(bool(len(keep))), available=int(keep.any()),
                       multiple=int(keep.sum() >= 2), contrast=int(rank > 0),
                       independent=int(rank >= 2), full_multi=int(rank >= 2 and result['full']))
            if split == 'train':
                result['fit'] = confidence(diff[:, y[j] >= 0])
                cnt.update(eligible=int(result['fit']['rank'] > 0))
            cases[i] = dict(count=len(keep), active=int(keep.sum()), **result)
        reports[split] = dict(cnt)
    offset = train_offset(geo, y, scenes)
    with np.load(fit_a/'scores.npz', allow_pickle=False) as pred:
        require(np.array_equal(offset[231:], pred['local']), 'offset mismatch')
    with (out/'offset.npz').open('xb') as f:
        np.savez(f, logit=offset, fold=fold)
    save(out/'cases.json', cases)
    save(out/'coverage.json', reports)
    save(out/'done.json', dict(source=info, coverage=sha(out/'coverage.json'),
                               cases=sha(out/'cases.json'), offset=sha(out/'offset.npz'),
                               base=sha(fit_a/'done.json'),
                               tracks=[sha(t/'done.json') for t in tracks]))
    print(reports)


if __name__ == '__main__':
    d, prep, a, out, *folders = map(Path, sys.argv[1:])
    verify(d, prep, a, out, folders[:3], folders[3:])

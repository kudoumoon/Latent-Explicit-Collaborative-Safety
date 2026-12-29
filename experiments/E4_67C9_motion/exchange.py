"""Post-hoc attribution by permutations within histories. No retraining."""
from itertools import permutations
import json
from pathlib import Path
import sys

import numpy as np

from wms.safemove import require
from wms.smb import Development
from .fit import ledger
from .metrics import evaluate, _rectangles
from .physical import verify_input
from .prepare import save, sha
from .score import dispatch, read_scores, paired
from .support import valid_sources


def versions(base, d, c):
    require(d.shape == (len(c), len(base)) and len(c) <= 3, 'observed source support')
    actual = base + c @ d
    if len(c) < 2:
        return np.stack([actual]*3)
    roll = base + np.roll(c, 1) @ d
    mean = base + c.mean()*d.sum(axis=0)
    by_perm = np.mean([base + np.asarray(p) @ d for p in permutations(c)], axis=0)
    centered = (c-c.mean()) @ (d-d.mean(axis=0))
    require(np.allclose(mean, by_perm, rtol=0, atol=1e-10) and
            np.allclose(actual-mean, centered, rtol=0, atol=1e-10), 'permutation identity')
    return np.stack([actual, roll, mean])


def transitions(s, ref, mask, scenes):
    a, b = s >= 0, ref >= 0
    gains, losses = mask & a & ~b, mask & ~a & b
    add, drop = gains.sum(axis=(1, 2)), losses.sum(axis=(1, 2))
    _, idx = np.unique(scenes, return_inverse=True)
    pos, neg = np.bincount(idx, weights=add), np.bincount(idx, weights=drop)
    net = pos-neg
    leave = net.sum()-net
    return dict(n=int(mask.sum()), alarms=int((a & mask).sum()), prior=int((b & mask).sum()),
                added=int(pos.sum()), removed=int(neg.sum()), net=int(net.sum()),
                add_scenes=int((pos > 0).sum()), loss_scenes=int((neg > 0).sum()),
                add_peak=int(pos.max()), loss_peak=int(neg.max()),
                leave_one_net=[int(leave.min()), int(leave.max())])


def review(scores, base, y, gate, scenes, multi):
    s, roll, mean = scores
    ok = (np.arange(34) != 1) & gate
    mask = {'dynamic': ok & (y == 1), 'free': ok & (y == 0), 'contact': ok & (y == 2)}
    mask.update({'multi_'+k: v & multi[:, :, None] for k, v in mask.items()})
    panel = {'original': s, 'roll': roll, 'mean': mean, 'base': base}
    metrics = {k: evaluate(x, y, gate, scenes) for k, x in panel.items()}
    _, (g, p, i, j, a, b), _ = next(_rectangles(y, gate))
    require(len(g) == 415, 'main panel')

    def rank_changes(ref):
        def order(x):
            diff = np.stack([x[g, r, a]-x[g, r, b] for r in (i, j)])
            return np.where(np.abs(diff) <= 1e-9, 0., np.sign(diff))
        x, z = order(s), order(ref)
        return dict(any_order_change=int(np.any(x != z, axis=0).sum()),
                    strict_reversal=int(np.any(x*z < 0, axis=0).sum()))

    return {k: dict(primary=metrics[k]['main']['rate']['primary'],
                    four_correct=metrics[k]['main']['rate']['four_correct'],
                    paired=paired(metrics['original'], metrics[k]),
                    order=rank_changes(v),
                    transitions={name: transitions(s, v, m, scenes) for name, m in mask.items()})
            for k, v in panel.items()}


def main(data, prep, support, fit_a, fit_c, fit_r, out, *tracks):
    info = verify_input(prep)
    a = read_scores(fit_a, info, 'A')['local']
    proof, c_meta, r_meta = [json.loads((p/'done.json').read_bytes()) for p in
                             (support, fit_c, fit_r)]
    require(proof['source'] == info and proof['base'] == sha(fit_a/'done.json')
            and proof['tracks'] == [sha(p/'done.json') for p in tracks]
            and c_meta['inputs'][2] == sha(support/'done.json')
            and c_meta['sizes'] == sha(fit_c/'sizes.npz'), 'support')
    with np.load(fit_c/'sizes.npz', allow_pickle=False) as f:
        size = f['all_counts']
    files = ledger(tracks, info['geo'])
    d = []
    for i in sorted(files):
        with np.load(files[i], allow_pickle=False) as tr:
            keep = valid_sources(tr)
            require(keep.sum() == size[int(i)], 'source count drift')
            if int(i) >= 231:
                d.append((tr['accel']-tr['velocity'])[keep])
    require(size.shape == (321,) and size.sum() == 424 and size[:231].sum() == 318, 'C0')
    scores = {}
    replay = {}
    for folder, stage, meta in [(fit_c, 'C', c_meta), (fit_r, 'R', r_meta)]:
        orig = read_scores(folder, info, stage)
        require(meta['coeff'] == sha(folder/'coeff.npz'), 'coefficient integrity')
        with np.load(folder/'coeff.npz', allow_pickle=False) as f:
            for k in f.files:
                if stage == 'C' and k == 'H_local_roll':
                    continue
                val = f[k]
                require(val.shape == (424,) and np.isfinite(val).all(), 'source weights')
                rows = np.split(val, size.cumsum()[:-1])[231:]
                out3 = np.stack([versions(b, dj, c) for b, dj, c in zip(
                    a, d, rows, strict=True)], axis=1)
                require(np.array_equal(out3[0], orig[k]), 'frozen score replay '+k)
                if k == 'H_local':
                    # The original intervention rolls the feature matrix before
                    # dot products. Use its archived coefficients for exact replay.
                    stored = np.split(f['H_local_roll'], size.cumsum()[:-1])[231:]
                    rolled = np.stack([b + v @ dj for b, dj, v in zip(a, d, stored, strict=True)])
                    require(np.array_equal(rolled, orig['H_local_roll']), 'frozen roll')
                    replay['max_roll_difference'] = float(np.max(np.abs(out3[1]-rolled)))
                    replay['different_cells'] = int(np.sum(out3[1] != rolled))
                    require(replay['max_roll_difference'] < 1e-10 and
                            np.array_equal(rolled >= 0, out3[1] >= 0), 'coefficient roll drift')
                    out3[1] = rolled
                key = stage+'_'+k if stage == 'C' else k
                require(key not in scores, 'name collision')
                scores[key] = out3
    require(len(scores) == 21, 'complete controls')
    with (out/'variants.npz').open('xb') as f:
        np.savez(f, **scores)
    ix, y, gate, scenes = dispatch(Development(data, split='dev'), prep)
    multi = size[231:][ix[:, :, 0]//34] >= 2
    require(multi.sum() == 26, 'multi')
    summary = {k: review(v.reshape(3, -1)[:, ix], a.ravel()[ix], y, gate, scenes, multi)
               for k, v in scores.items()}
    save(out/'exchange.json', summary)
    save(out/'replay.json', replay)
    save(out/'done.json', dict(inputs=[sha(p/'done.json') for p in (support, fit_a, fit_c, fit_r)],
                               replay=sha(out/'replay.json'), variants=sha(out/'variants.npz'),
                               exchange=sha(out/'exchange.json')))
    print('verified', len(scores), 'assignments')


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))

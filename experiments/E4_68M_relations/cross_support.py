"""M53: transfer a source's local support to alternative movements.
OUT POINTSET SITE. Offline only. No retraining or tuning.
"""
from pathlib import Path
import json
import sys

import numpy as np
from scipy.special import softmax

from . import point_support as ps
from .leverage import check, digest, load, pinned, seal
from .signature_targets import save

PIN = '895456a42daa6aa73b28d802e0b7ade3cbdb0476f1b450c2102151185b84f4ef'
SEED = 6853
N = 256
METHODS = ['joint', 'size', 'depth', 'plain', 'group', 'wrong', 'target_depth']


def subsets(hit, label):
    """Only the local intersection is adjudicated."""
    check(hit.shape == label.shape and hit.dtype == bool, 'subset')
    count = hit.sum(1)
    active = (hit & (label != 3)).sum(1)
    pos = (hit & (label == 0)).any(1)
    neg = (active > 0) & ~pos & ~(hit & (label == 2)).any(1)
    proper = (count > 0) & (count < hit.shape[1])
    i, j = np.nonzero((pos & proper)[:, None] & (neg & proper))
    same = (hit[i] == hit[j]).all(1)
    return i, j, same, (count[i] == count[j]) & (active[i] == active[j]), (
        int(proper.sum()), int((proper & pos).sum()), int((proper & neg).sum()))


def wins(delta):
    return (delta > 1.e-12)+.5*(np.abs(delta) <= 1.e-12)


def mean_rows(h, comp, rows):
    per = {int(i): rows[h == i].mean(0) for i in np.unique(h)}
    values = {int(c): np.mean([v for i, v in per.items() if comp[i] == c], axis=0)
              for c in np.unique(comp[list(per)])}
    return len(per), values


def population(records, comp):
    if not records:
        return dict(groups=0, comparisons=0, macro=None, components={})
    rows = np.asarray(records)
    histories, values = mean_rows(rows[:, 0].astype(int), comp, rows[:, 3:])
    avg = np.mean(list(values.values()), 0)
    m = len(METHODS)
    return dict(groups=len(rows), comparisons=int(rows[:, 2].sum()), histories=histories,
                macro=dict(zip(METHODS, avg[:m].tolist())),
                components={c: v[:m].tolist() for c, v in values.items()},
                perm_mean=float(avg[m:].mean()), perm_ge=int((avg[m:] >= avg[0]-1.e-12).sum()),
                perm_interval=np.quantile(avg[m:], [.025, .975]).tolist())


def donor(hit, labels, w, target, rng):
    i, j, same, matched, counts = subsets(hit, labels)
    if not len(i):
        return counts, np.empty((0, 4), int), None
    delta = hit[i].astype(float)-hit[j]
    order = rng.permuted(np.tile(np.arange(w.shape[1]), (N, 1)), axis=1)
    pred = np.c_[delta @ w.T, target[i]-target[j], delta @ w[0, order].T]
    check((np.abs(pred[matched, 1]) < 1.e-12).all(), 'count control')
    return counts, np.column_stack([i, j, same, matched]), wins(pred)


def same_point(hit, truth, score, depth, comp):
    rows = []
    for h in range(len(hit)):
        for p in np.flatnonzero((hit[h] & (truth[h] == 0)).any(0) &
                                (hit[h] & (truth[h] == 1)).any(0)):
            i, j = np.nonzero((hit[h, :, p] & (truth[h, :, p] == 0))[:, None] &
                              (hit[h, :, p] & (truth[h, :, p] == 1)))
            values = []
            for s in [score, depth]:
                values.append(wins(s[h, i, p]-s[h, j, p]))
            rows.append([h, p, len(i), *(x.mean() for x in values),
                         int((values[0] != values[1]).sum())])
    if not rows:
        return dict(points=0, comparisons=0, macro=None)
    x = np.array(rows)
    n, per = mean_rows(x[:, 0].astype(int), comp, x[:, 3:5])
    return dict(points=len(x), comparisons=int(x[:, 2].sum()), histories=n, components=len(per),
                different=int(x[:, 5].sum()), macro=np.mean(list(per.values()), 0).tolist(),
                by_component={c: v.tolist() for c, v in per.items()})


def run(z, truth, comp):
    rng = np.random.default_rng(SEED)
    table = z['hy_held_table']
    h, k, a, _, n = table.T
    group, start = ps.group_indices(n)
    p = z['hy_held_sites']
    x = z['hy_held_x']
    keep = h[group] < 39
    ij = h[group][keep], a[group][keep], p[keep]
    depth, score = np.zeros_like(truth, float), np.zeros_like(truth, float)
    logits = {key: z['hy_'+key+'_logit'] for key in ['joint', 'plain', 'group', 'wrong']}
    depth[ij] = x[keep, 1]
    score[ij] = logits['joint'][keep]
    hit = depth > .001
    check(hit.sum() == keep.sum(), 'single assignment')
    # M52 uses one common linear contribution. Test the implied action ordering identity.
    slopes = z['hy_joint_theta'][:, 2]
    base = np.where(hit, score-slopes[z['fold'][:39], None, None]*depth, np.nan)
    mask = hit.any(1)
    fields = base.transpose(0, 2, 1)[mask]
    drift = float(np.nanmax(np.nanmax(fields, 1)-np.nanmin(fields, 1)))
    check(drift < 1.e-9, 'action residual not shared')
    records = dict(matched=[], different=[], identical=[])
    details, census = [], []
    for g in np.flatnonzero(h < 39):
        b = h[g]
        sl = slice(start[g], start[g]+n[g])
        sites = p[sl]
        overlaps = hit[b][:, sites]
        check(overlaps[a[g]].all(), 'donor roster')
        w = np.vstack([softmax(logits['joint'][sl]), np.full(n[g], 1/n[g]),
                       x[sl, 1]/x[sl, 1].sum(),
                       *(softmax(logits[m][sl]) for m in ('plain', 'group', 'wrong'))])
        counts, pairs, pred = donor(overlaps, truth[b][:, sites], w, depth[b][:, sites].sum(1), rng)
        census.append([int(b), int(g), int(a[g]), int(n[g]), *counts])
        if not len(pairs):
            continue
        same, match = pairs[:, 2:].astype(bool).T
        for key, select in [('matched', match & ~same), ('different', ~same), ('identical', same)]:
            if select.any():
                records[key].append([int(b), int(g), int(select.sum()), *pred[select].mean(0)])
        for row, win in zip(pairs.tolist(), pred):
            details.append([int(b), int(g), int(a[g]), *row, *win[:len(METHODS)].tolist()])
    summary = {k: population(v, comp) for k, v in records.items()}
    return dict(sizes=np.sum(census, 0)[4:].tolist(), census=census, details=details,
                groups=len(census), panels=summary, slopes=slopes.tolist(), drift=drift,
                point=same_point(hit, truth, score, depth, comp)), records


def main(out, pointset, site):
    check(pinned(out, site) == ps.gf.sc.al.c.SITE and digest(site/'sites.npz') ==
          json.loads((site/'done.json').read_bytes())['files']['sites.npz'], 'site')
    with load(out, pointset, PIN) as z, np.load(site/'sites.npz') as loc:
        check(np.array_equal(z['fold'][:39], loc['fold']), 'fold identity')
        truth = ps.gf.sc.cs.classify(loc['masks_active'][:, None], loc['lower_m'], loc['upper_m'])
        result, rows = run(z, truth, loc['component'])
    files = {'cases.npz': save(out, 'cases.npz', **{k: np.asarray(r) for k, r in rows.items()})}
    seal(out, files=files, script=digest(Path(__file__)), pointset=PIN, site=ps.gf.sc.al.c.SITE,
         seed=SEED, repeats=N, methods=METHODS, **result,
         scope='Development only. Census h group donor n proper positive negative. '
               'Details h group donor positive negative same matched wins by method. '
               'Point: joint then depth. Repeated overlaps are not independent.')


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))

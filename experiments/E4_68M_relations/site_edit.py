"""M8c. Intervene on the historical path read of one present centre, with no refits.

python -B -m experiments.E4_68M_relations.site_edit OUT MODEL CLOCK PREP TARGET OWNERS GROUP DATA MATERIAL
"""
import json
from pathlib import Path
import sys

import numpy as np

from experiments.E4_68F_relations.score import check, digest
from experiments.E4_68G_relations.feedback import seal
from . import material_exchange as mx, material_score as ms
from . import transport_basis as tb, transport_score as ts


def replace_one(base, other):
    """Maximum after replacing i, for every i. Equal maxima remain after removing one."""
    check(base.shape == other.shape and base.shape[-1] > 1, 'site alignment')
    top = np.partition(base, -2, axis=-1)[..., -2:]
    without = np.where(base == top[..., 1:], top[..., :1], top[..., 1:])
    return np.maximum(without, other)


def risk(peak, fixed, fold, laws):
    """P(F) + P(not F) * P(A | not F), in float64."""
    check(peak.shape[:2] == fixed.shape and len(fold) == len(fixed), 'readout rows')
    w, b = np.array([(float(laws[k]['weight'][0, 0]), float(laws[k]['bias'][0]))
                     for k in fold]).T
    tail = (1,)*(peak.ndim-1)
    fp = ms.probability(fixed).reshape(fixed.shape + (1,)*(peak.ndim-2))
    cond = ms.probability(peak.astype(float)*w.reshape((-1, *tail))+b.reshape((-1, *tail)))
    return fp+(1.-fp)*cond


def locations(prep, clock, truth):
    """Projection coincidence is an upper bound on available matching reads."""
    with np.load(clock/'material.npz') as z:
        past = z['past']
    with np.load(prep/'public.npz') as z:
        bank = tb.build(z, 'cpu')
        depth = z['z'].reshape(len(past), 49, -1).astype(float)
        k = z['k'].astype(float)
    check(np.array_equal(truth['valid'], bank.valid.numpy()), 'same current grid')
    ids = np.arange(past.shape[2])[None, :, None]
    match = np.zeros_like(truth['mask'])
    all_reads = np.zeros_like(match)
    for t, frame in enumerate(tb.TIMES):
        j = ms.FRAMES.index(frame)
        old, known, _, _ = tb.queries(past[:, j, :, None], k, depth[:, frame])
        address = bank.address[..., t].numpy()
        used = bank.available.numpy() & bank.visible[..., t].numpy() & (address != ids)
        match |= (used & known & (address == old)).any(-1)
        all_reads |= used.any(-1)
    return match & truth['mask'], all_reads


def read(model, meta, arm, seed):
    path = model/f'{arm}_{seed}.npz'
    row = ms.read(path, meta['files'][path.name])
    with np.load(path) as z:
        row.update(log=z['support'], frozen=z['fixed_law_risk'])
    return row


def edit(model, meta, fold, masks, opportunities):
    scores, drift = {}, {}
    for seed in ms.SEEDS:
        law = mx.laws(model, meta, 'transport', seed, fold)
        full, same = [read(model, meta, arm, seed) for arm in ('transport', 'redirect')]
        check(all(np.array_equal(full[k], same[k]) for k in ('fixed', 'source')),
              'fixed marginal or membership changed')
        x, y = full['log'], same['log']
        check(np.allclose(x.transpose(0, 2, 1)[~opportunities],
                          y.transpose(0, 2, 1)[~opportunities], atol=2.e-6, rtol=0.),
              'changed without an alternative address')
        peaks = dict(full=x.max(-1), same=y.max(-1),
                     remove=replace_one(x, y), add=replace_one(y, x))
        for name, mask in masks.items():
            peaks[name] = np.where(mask, x, y).max(-1)
        for name, peak in peaks.items():
            p = risk(peak, full['fixed'], fold, law)
            if name in ('full', 'same'):
                expected = (full if name == 'full' else same)['frozen']
                check(np.array_equal(p >= ms.THRESHOLD, expected >= ms.THRESHOLD)
                      and np.allclose(p, expected, atol=1.e-6, rtol=0.), 'baseline drift')
                drift[f'{seed}_{name}'] = float(abs(p-expected).max())
            scores.setdefault(name, []).append(p)
    return {k: np.mean(v, axis=0) for k, v in scores.items()}, drift


def stats(p, code, contact, swap, full):
    alarm = p >= ms.THRESHOLD
    h, a, k, b = swap.T
    return dict(miss=int(((code > 0) & ~alarm).sum()),
                free=int(((code == 0) & ~contact & alarm).sum()),
                contact=int((contact & alarm).sum()),
                swap_win=int((p[h, a] > p[k, b]).sum()),
                swap_both=int((alarm[h, a] & ~alarm[k, b]).sum()),
                different=int((alarm != full).sum()))


def effects(p, masks, code, component):
    base, alt = p['full'], p['same']
    flag, ref = base >= ms.THRESHOLD, alt >= ms.THRESHOLD
    changed = ref != flag
    remove = (p['remove'] >= ms.THRESHOLD) != flag[..., None]
    add = (p['add'] >= ms.THRESHOLD) != ref[..., None]
    counts = {}
    for name, mat in [('remove', remove), ('add', add)]:
        counts[name] = dict(changed_actions=int(mat.any(-1).sum()),
                            changes=int(mat.sum()), other_actions=int((~changed & mat.any(-1)).sum()),
                            single=int((changed & (mat.sum(-1) == 1)).sum()),
                            multiple=int((changed & (mat.sum(-1) > 1)).sum()),
                            none=int((changed & ~mat.any(-1)).sum()))
    rows = []
    for h, a in zip(*np.where(changed)):
        indices = np.flatnonzero(remove[h, a] | add[h, a])
        sites = []
        for c in indices:
            sites.append(dict(index=int(c), remove=float(p['remove'][h, a, c]),
                              add=float(p['add'][h, a, c]),
                              kinds=[m for m, q in masks.items() if q[h, a, c]],
                              remove_flips=int(remove[h, :, c].sum()),
                              add_flips=int(add[h, :, c].sum())))
        rows.append(dict(history=int(h), action=int(a), component=int(component[h]),
                         code=int(code[h, a]), full=float(base[h, a]), same=float(alt[h, a]),
                         sites=sites))
    return counts, rows


def bounds(xyz, points, lower, upper):
    """Same rigid part, same clock. Distance to a capsule and its temporal min are 1-Lipschitz."""
    radii = np.linalg.norm(xyz[:, None]-points[None], axis=-1)
    check(len(points) and np.isfinite(radii).all() and np.isfinite(lower).all()
          and np.isfinite(upper).all() and (lower <= upper).all(), 'part intervals')
    low = np.max(lower[None]-radii[..., None], axis=1)
    high = np.min(upper[None]+radii[..., None], axis=1)
    check((low <= high).all(), 'inconsistent rigid-part bounds')
    return low, high


def intervals(clock, code, mask, prep):
    meta = json.loads((clock/'done.json').read_bytes())
    check(digest(clock/'scoring.npz') == meta['files']['scoring.npz'], 'auxiliary hash')
    with np.load(prep/'public.npz') as z, np.load(clock/'scoring.npz') as data:
        obs = data['point_row']
        points, lower, upper = (data[k] for k in ('p', 'lower', 'upper'))
        check(np.array_equal(data['code'], code), 'scoring alignment')
        xyz = ts.ray_motion.estimate(z).point
    shape = (*code.shape, mask.shape[-1])
    lo, hi = np.full(shape, np.nan), np.full(shape, np.nan)
    for h, active in enumerate(mask):
        idx = obs == h
        sites = np.flatnonzero(active)
        for start in range(0, len(sites), 32):
            at = sites[start:start+32]
            lo[h, :, at], hi[h, :, at] = bounds(xyz[h, at], points[idx], lower[idx], upper[idx])
    return lo, hi


def main(out, model, clock, prep, target, owners, group, data, material):
    component = ms.witness_score.components(group, data)
    ref, old, action, labels, code, sets, truth = ms.inputs(out, material, clock, prep, target, owners)
    pin, meta = ts.manifest(out, model, old)
    swap = ms.cs.roster(action, code, sets, component)['swap']
    with np.load(group/'partition.npz') as z:
        fold = z['fold'][:len(code)]
    match, opportunity = locations(prep, clock, truth)
    sync = labels['aux'] == 1
    masks = dict(active=np.broadcast_to(truth['mask'][:, None], sync.shape),
                 projected=np.broadcast_to(match[:, None], sync.shape), sync=sync)
    lo, hi = intervals(clock, code, truth['mask'], prep)
    masks.update(penetrating=hi < -.001, separated=lo > 0.)
    masks.update({'exclude_'+k: ~v for k, v in list(masks.items())})
    p, drift = edit(model, meta, fold, masks, opportunity)
    counts, rows = effects(p, masks, code, component)
    for item in rows:
        for site in item['sites']:
            at = item['history'], item['action'], site['index']
            if np.isfinite(lo[at]):
                site['clearance_mm'] = [float(lo[at]*1000), float(hi[at]*1000)]
    summary = {k: stats(v, code, labels['contact'], swap, p['full'] >= ms.THRESHOLD)
               for k, v in p.items() if v.ndim == 2}
    archive = out/'sites.npz'
    with archive.open('xb') as fp:
        np.savez_compressed(fp, **p, swap=swap, component=component, code=code, contact=labels['contact'],
                            masks_active=truth['mask'], masks_projected=match, masks_sync=sync,
                            opportunity=opportunity, fold=fold, lower_m=lo, upper_m=hi)
    print(summary, counts, rows, flush=True)
    seal(out, train=pin, material=ref, clock=meta['clock'], files={archive.name: digest(archive)},
         script=digest(Path(__file__)), seeds=ms.SEEDS, drift=drift, actions=int(code.size),
         opportunities=int(opportunity.sum()), centres=int(truth['mask'].sum()),
         matches=int(match.sum()), threshold=ms.THRESHOLD, methods=summary,
         interventions=counts, transitions=rows,
         scope='F3 development post hoc only. Frozen path weights from true versus same-cell HY '
         'reads, identical membership and fixed logits. Add/remove one centre under all seeds. '
         'Projected is an off-site projection match on at least one available path, not visibility. '
         'Sync marks a positive tile. Bounds assume rigid co-motion and measured centre depth. Masked edits use privileged labels for attribution only. '
         'No recalibration, new perception, execution or decision authority.')


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))

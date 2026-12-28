"""C18-A. A coarse ray can propose a review. Only a registered measurement can veto."""
from pathlib import Path
import sys

import numpy as np

from wms.safemove import require
from wms.spatial import Body, EPS, distances


def first_entry(xyz, axis):
    """Infimum of travel at which each *sample* penetrates. Infinity means no entry."""
    require(xyz.ndim == 2 and xyz.shape[1] == 3 and np.isfinite(xyz).all()
            and axis.shape == (2,) and abs(axis @ axis - 1.) < 1.e-9, 'world rays')
    along = xyz[:, :2] @ axis
    transverse = xyz[:, :2] @ np.array([-axis[1], axis[0]])
    z = np.maximum(0., abs(xyz[:, 2] - 1.) - Body.half)
    room = (Body.radius - EPS)**2 - transverse**2 - z**2
    half = np.sqrt(np.maximum(0., room))
    return np.where((room > 0.) & (along+half > 0.), np.maximum(0., along-half), np.inf)


def triggers(g4, g8, r4, r8, z4, z8):
    require(all(a.shape == g4.shape and np.isfinite(a).all()
                for a in (g4, g8, r4, r8, z4, z8))
            and all((a > 0).all() for a in (r4, r8, z4, z8)), 'registered rays')
    approach = g4 - g8 > EPS
    q = (g8 <= r8) & ((g4 > r4) | approach)
    return dict(segment=q, near=g8 <= r8, approach=approach, depth=z4-z8 > EPS,
                strict=(g4 >= -EPS) & (g8 < -EPS))


def select(mask, gap, visual, tile):
    eligible = np.flatnonzero(mask)
    if not eligible.size:
        return -1
    order = np.lexsort((tile[eligible], gap[eligible], -visual[eligible]))
    return int(tile[eligible[order[0]]])


def readings(root, a, tag):
    from experiments.E4_67C16_value import controlled as d
    from experiments.E4_67C17_intent import transfer as c
    source = d.Archive(root, 'panel') if tag == 'A' else c.Archive(root, 's67c4scene1')
    for n, i in enumerate(range(d.N) if tag == 'A' else a['i']):
        cam = source.read(f'numeric/{i:03d}.npz')
        obs = source.read(f'{i:03d}.npz')
        import io
        with np.load(io.BytesIO(cam), allow_pickle=False) as f:
            pose = f['camera_cv'][[4, 8]]
            require(np.array_equal(f['K_rgb'], d.K) and np.array_equal(pose[0], pose[1])
                    and np.array_equal(f['t_s'], np.arange(13)/24), 'ray registration')
        with np.load(io.BytesIO(obs), allow_pickle=False) as f:
            require(np.array_equal(f['loc'], a['ids'][n, :, 4]), 'registration ids')
            yield n, pose[0], f['dep'][[4, 8]], f['axes']


def schedule(root, a, stored, tag):
    from experiments.E4_67C16_value import controlled as d
    original = stored[tag+'_request']
    rank = stored[tag+'_rank']
    active = (a['base'] == 'PASS') & ~original
    require(not ((a['old'].sum(-2) > 0) & active).any()
            and (np.diff(a['old'], axis=-1) >= 0).all(), 'old support not an extra trigger')
    names = ('segment', 'H', 'opposite', 'RGB', 'F_at_Q', 'near', 'approach',
             'depth', 'strict', 'F_RGB', 'F_H')
    rx = {k: np.full(rank.shape, -1, dtype=int) for k in names}
    v, u = np.indices((60, 80))
    u, v = (u+.5)*10.4-.5, (v+.5)*8.-.5
    footprint = .5*np.hypot(10.4/d.K[0, 0], 8./d.K[1, 1])
    pixels = (26*((v+.5)//32)+((u+.5)//32)).astype(int)
    entry = np.full((*rank.shape[:2], 2, 9), np.inf)
    nrays = np.zeros(rank.shape[:2], int)
    only_new = np.zeros_like(original)
    for i, pose, pair, axes in readings(root, a, tag):
        for s, axis in enumerate(axes):
            ids = a['ids'][i, s]
            hit = np.isin(pixels, ids)
            nrays[i, s] = int(hit.sum())
            tile = np.searchsorted(ids, pixels[hit])
            # Reproject as C17 does for the archived support consistency test.
            require(np.array_equal(d.coarse(pair[1:], pose[None], axis, ids)[0],
                                   a['low'][i, s]), 'C17 coarse replay')
            z = pair[:, hit]
            points = [d.unproject(u[hit], v[hit], depth, pose) for depth in z]
            for t, p in enumerate(points):
                np.minimum.at(entry[i, s, t], tile, first_entry(p, axis))
            zero = np.zeros_like(z[0])
            for j, length in enumerate(d.LENGTHS):
                ix = i, s, j
                g = [distances(x, d.path(axis, length), Body.half)-Body.radius for x in points]
                masks = triggers(*g, *(footprint*z), *z)
                require(np.array_equal(entry[i, s] < length, np.stack(
                    [np.bincount(tile, weights=x < -EPS, minlength=9) > 0 for x in g])),
                    'strict interval agreement')
                only_new[ix] = masks['segment'].any() and not (
                    masks['segment'] & masks['approach']).any()
                for k, mask in masks.items():
                    rx[k][ix] = select(mask, g[1], zero, tile)
                for k, visual in [('H', a['H'][i, s]), ('opposite', a['H'][i, 1-s]),
                                  ('RGB', a['RGB'][i, s])]:
                    rx[k][ix] = select(masks['segment'], g[1], visual[tile], tile)
                for k in ('RGB', 'H'):
                    choice = stored[tag+'_policy_'+k+'_rank'][ix]
                    if choice != 4:
                        rx['F_'+k][ix] = choice
                    if k == 'H' and masks['segment'].any():
                        rx['F_at_Q'][ix] = choice
    require(nrays.min() > 0, 'incomplete history')
    extra = {k: active & (v >= 0) for k, v in rx.items()}
    plan = {k+'_request': original | e for k, e in extra.items()}
    plan.update({k+'_rank': np.where(e, rx[k], rank) for k, e in extra.items()})
    plan.update(original_request=original, original_rank=rank)
    return plan, dict(entry_m=entry, rays=nrays, only_new=active & only_new)


def main(out, root, parent, a1, c1):
    from experiments.E4_67C17_intent import replay, support, mechanism
    from experiments.E4_67C16_value import controlled as d
    from experiments.E4_67C11_value.intake import dump
    src = replay.load(parent, support.PARENT, 'requests')
    folders = {'A': a1, 'C': c1}
    plans, extra, observed, result, final = {}, {}, {}, {}, {}
    for tag, folder in folders.items():
        observed[tag] = replay.load(folder, mechanism.RECEIPTS[tag], 'observed')
        plans[tag], extra[tag] = schedule(root, observed[tag], src, tag)
    def flatten(table):
        return {p+'_'+k: v for p, block in table.items() for k, v in block.items()}
    pin = d.seal(out/'requests.npz', {**flatten(plans), **flatten(extra)})
    reply = replay.load(parent, support.PARENT, 'replies')
    for tag, folder in folders.items():
        a, plan, record = observed[tag], plans[tag], extra[tag]
        truth = replay.load(folder, mechanism.RECEIPTS[tag], 'private', ('truth',))['truth']
        groups = np.arange(len(truth))//(28 if tag == 'A' else 30)
        res, final[tag] = replay.assessment(a, plan, reply[tag] > 0, truth, groups)
        base, orig = a['base'], plan['original_request']
        missed = (base == 'PASS') & (truth == 'PENETRATION')
        for k, row in res.items():
            add = plan[k+'_request'] & ~orig
            require(not (plan[k+'_rank'][orig] != plan['original_rank'][orig]).any(),
                    'changed original')
            # Recompute random-address expectation for additional checks only.
            row['random_timing_oracle_extra'] = replay.expectation(
                base == 'PASS', orig, plan[k+'_request'], missed & (reply[tag] > 0).any(2), groups)
            row['random_tile_extra'] = float((add*missed*(reply[tag] > 0).mean(2)).sum())
            row['extra_by_length'] = add.sum((0, 1)).tolist()
            row['extra_by_group'] = [int(add[groups == g].sum()) for g in np.unique(groups)]
            row['extra_truth'] = {y: int((add & (truth == y)).sum()) for y in d.Y}
        require(res['original']['fixed'] == (26 if tag == 'A' else 32), 'frozen C17')
        result[tag] = dict(policy=res, ray_pairs=int(record['rays'].sum()),
                           new_without_approach=int(record['only_new'].sum()))
    dump(out/'done.json', dict(parent=support.PARENT, observed=mechanism.RECEIPTS,
                               requests=pin, private=d.seal(out/'private.npz', flatten(final)),
                               summary=dump(out/'summary.json', result)))


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))

"""Time-bound re-observation under the controlled C19 cylinder contract."""
from functools import lru_cache
from pathlib import Path
import sys

import numpy as np

from wms.arrival_certificate import extremum
from wms.review_certificate import Raster, ReviewBook
from wms.review_value import inclusion_by_group
from wms.safemove import require
from wms.spatial import Body, EPS
from experiments.E4_67C11_value.intake import dump
from experiments.E4_67C11_value.ray_extract import _npz
from experiments.E4_67C16_value import controlled as d
from experiments.E4_67C17_intent import replay
from experiments.E4_67C18_validity import clearance, stress, timed
from experiments.E4_67C19_validity import expiry, value

LEARN = 'f3b74db923689ff3aeb59fcab2368c62a1a0d10ce2ff44f85965ba2a71ca53ea'
NEW = '54c54c1c8ee3d656d431c7530e81ff534a574b0d94f551f98a6330ede878d3aa'
DELAYS = (0., 1/24, 1/6)
AGE = 4/24
V = expiry.V
# Calibration of C19-E1. No import of the GPU capture and renderer stack.
SLOPE = (np.arange(416)-207.5)/(d.K[0, 0]/2)
THETA = np.concatenate([np.arctan(SLOPE)+np.deg2rad(a) for a in (-20., 20.)])
WIDTH = len(THETA)
N = 108


def hit(axis, points):
    along = points[:, :2] @ axis
    cross = np.hypot(points[:, :2] @ np.array([-axis[1], axis[0]]),
                     np.maximum(np.abs(points[:, 2]-1.)-Body.half, 0.))
    cost = np.asarray([extremum(along, cross, length, V)[0] for length in d.LENGTHS])
    return (timed.R-cost.min(1))/V, cost.argmin(1)


def baseline(panel, a):
    _, _, entries = stress.inputs(panel)
    v, u = np.indices((60, 80))
    values = []
    for i, row in enumerate(entries):
        data = _npz(panel/f'{i:03d}.npz', row['obs'], ('dep', 'old', 'axes', 'loc'))
        require(np.array_equal(data['axes'], a['axes'][i]), 'coarse alignment')
        xyz = d.unproject((u+.5)*832/80-.5, (v+.5)*480/60-.5, data['dep'][8], a['pose'][i])
        values.append([hit(axis, xyz) for axis in a['axes'][i]])
    return np.array(values).transpose(2, 0, 1, 3)


def weights(p, a, q, active):
    risk = p['H_risk']
    address = p['H_tile'].max(2)
    credit = dict(uniform=np.zeros_like(risk), pending=active, risk=risk, address=address,
                  dual=np.maximum(risk, address), conflict=p['H_request'],
                  geometry=np.maximum(p['E_risk'], p['E_tile'].max(2)),
                  opposite=np.maximum(p['opposite_H_risk'], p['opposite_H_tile'].max(2)),
                  previous=a['old'].any(2), q=q['H'][..., 0], q_geo=q['E'][..., 0])
    return {k: inclusion_by_group((active*x).sum((1, 2)), value.FAMILY, 18)
            for k, x in credit.items()}


def spread(size):
    # Farthest-angle sampling from the two boundary rays, independent of depths.
    keep = [int(THETA.argmin()), int(THETA.argmax())]
    distance = np.min(abs(THETA[None, :]-THETA[keep, None]), axis=0)
    while len(keep) < size:
        k = int(distance.argmax())
        keep.append(k)
        distance = np.minimum(distance, abs(THETA-THETA[k]))
    return np.array(keep)


def subsets(a, pred):
    even = spread(416)
    repeat = lambda x: np.tile(x, (N, 1))
    result = dict(all=repeat(np.arange(WIDTH)), alternate=repeat(np.arange(0, WIDTH, 2)),
                  angular=repeat(even))
    for tag in ('H', 'E', 'opposite_H'):
        rank = pred[tag+'_rank']
        best = np.take_along_axis(a['ids'], rank, 2)
        centers = np.arctan(((best % 26+.5)*32-416)/d.K[0, 0])
        gap = np.min(abs(centers[..., None]-THETA), axis=(1, 2))
        result['local_'+tag] = np.argsort(gap, axis=1, kind='stable')[:, :416]
        gap[:, even[:208]] = np.inf
        result['mixed_'+tag] = np.hstack((repeat(even[:208]),
                                          np.argsort(gap, axis=1, kind='stable')[:, :208]))
    for k, s in result.items():
        require(s.shape == (N, WIDTH if k == 'all' else 416)
                and (np.diff(np.sort(s, axis=1), axis=1) > 0).all(), 'distinct addresses')
    return result


@lru_cache(maxsize=8)
def incidence(axis):
    x, b = expiry.masks()[:2]
    offsets = x[:, None]*axis+b[:, None]*np.array([-axis[1], axis[0]])-expiry.CAMERA
    return Raster.build(offsets, THETA, clearance.RADIUS-clearance.GUARD-expiry.HALF)


def measure(wide, axes, indices):
    # Same registered angles for every row. No unselected column supplies evidence.
    paths = np.zeros((N, WIDTH))
    results = np.empty((4, N, 2, 3))
    for i, subset in enumerate(indices):
        xyz = wide[i, subset]
        off = xyz[:, :2]-expiry.CAMERA
        require(np.max(abs(np.arctan2(off[:, 0], off[:, 1])-THETA[subset])) < 1.e-12,
                'measurement alignment')
        paths[i, subset] = np.linalg.norm(off, axis=1)-clearance.GUARD
        for j, axis in enumerate(axes[i]):
            blocked, selection = hit(axis, xyz)
            available = incidence(tuple(axis)).possible(paths[i])
            legacy = expiry.possible(axis, expiry.rays(xyz))
            require(not (available & ~legacy).any(), 'missing legacy exclusion')
            free = expiry.masks()[2][:, -1]
            results[:, i, j] = [blocked, free[:, available].min(1), subset[selection],
                                free[:, legacy].min(1)]
    return results


def read(initial, measured, sampled, delay):
    book = ReviewBook(initial.shape, expiry.MAX_AGE)
    book.write(0, -AGE, 0., np.stack((initial, np.full_like(initial, -1.))))
    origin = book.read(delay)[0]
    book.write(1, sampled, 0., measured)
    updated, owner = book.read(delay)
    require(not ((origin != 'UNKNOWN') & (updated != origin)).any(), 'proof invalidated')
    return origin, updated, owner


def metrics(y, state, original, weight):
    def count(mask):
        return float((weight[:, None, None]*mask).sum())
    z = {label+'_'+decision: count((y == label) & (state == decision))
         for label in d.Y for decision in d.OUTCOMES}
    result = {k: count((original == v) & (state == w) & (y == target))
              for k, v, w, target in [('correct_block', 'PASS', 'REJECT', 'PENETRATION'),
                                      ('restore_free', 'REJECT', 'PASS', 'FREE'),
                                      ('restore_contact', 'REJECT', 'PASS', 'CONTACT'),
                                      ('withdraw_pass', 'PASS', 'UNKNOWN', 'PENETRATION')]}
    return dict(z, **result)


def score(entries, gaps, v3):
    report = {}
    for name, (before, state, w, cost) in entries.items():
        cert = name not in ('v3', 'c17')
        new = (state != 'UNKNOWN') & (before == 'UNKNOWN')
        added = np.stack([np.sum(new & (state == k), axis=(1, 2))*w
                          for k in ('REJECT', 'PASS')], axis=1)
        by_family = added.reshape(3, 36, 2).sum(1)
        info = dict(rays=float(cost), extra=added.sum(0).tolist(), family=by_family.tolist())
        for j, scenario in enumerate(timed.SCENARIOS):
            g = gaps[:, j].reshape(v3.shape)
            y = np.where(g < -EPS, 'PENETRATION', np.where(g > EPS, 'FREE', 'CONTACT'))
            if cert:
                for x in (before, state):
                    require(not (((y == 'PENETRATION') & (x == 'PASS')) |
                                 ((y != 'PENETRATION') & (x == 'REJECT'))).any(), 'invalid proof')
            left = metrics(y, before, v3, 1.-w)
            right = metrics(y, state, v3, w)
            info[scenario] = {k: left[k]+right[k] for k in left}
            require(abs(sum(info[scenario][x+'_'+k] for k in d.OUTCOMES for x in d.Y)-648)
                    < 1.e-8, 'actions')
        report[name] = info
    return report


def run(out, panel, scored, learned, old, fresh):
    a = replay.load(scored, value.SCORED, 'observed', ('axes', 'ids', 'pose', 'old', 'base'))
    pred = replay.load(scored, value.SCORED, 'requests')
    forecast = replay.load(learned, LEARN, 'forecast', ('H', 'E'))
    init, anchors = baseline(panel, a)
    choose = subsets(a, pred)
    scheduling = {f'd{j}_{k}': w for j, delay in enumerate(DELAYS)
                  for k, w in weights(pred, a, forecast, init <= AGE+delay).items()}
    request = d.seal(out/'requests.npz', dict(**choose, **scheduling, coarse=init, ids=anchors))
    require((init > AGE).sum() == 105, 'initial C19-G')
    measurements, decisions, entries, exceptions = {}, {}, {}, {}
    all_rows = np.ones(N)
    for clock, source, timestamp, pin in [('archive', old, -AGE, expiry.SOURCE),
                                           ('new', fresh, 0., NEW)]:
        xyz = replay.load(source, pin, 'measurement', ('wide', 'axes'))
        require(np.array_equal(xyz['axes'], a['axes']), 'motion bank')
        for method, ids in choose.items():
            # The simulator independently wrote identical scans. Reuse geometric
            # reductions only after checking actual bit identity of both streams.
            name = clock+'_'+method
            if clock == 'archive':
                earlier = xyz['wide']
                receipt = measure(earlier, a['axes'], ids)
                measurements[method] = receipt
            else:
                require(np.array_equal(xyz['wide'], earlier), 'same recorded measurements')
                receipt = measurements[method]
            for j, delay in enumerate(DELAYS):
                before, state, owner = read(init, receipt[:2], timestamp, delay)
                _, legacy, _ = read(init, receipt[[0, 3]], timestamp, delay)
                prefix = f'd{j}_{clock}_'
                key = prefix+method
                decisions[key], decisions[key+'_owner'] = state, owner
                decisions[key+'_nearest'] = legacy
                if method == 'all':
                    decisions[f'd{j}_initial'] = before
                    entries[f'd{j}_initial'] = (before, before, all_rows, 0)
                    if j == 0 and clock == 'archive':
                        require([(legacy == k).sum() for k in ('REJECT','PASS')] == [134,292],
                                'C19-G full reference')
                    for s, w in scheduling.items():
                        if s.startswith(f'd{j}_'):
                            entries[prefix+'row_'+s[3:]] = (before, state, w, WIDTH*w.sum())
                else:
                    full = decisions[prefix+'all']
                    require(not ((state != 'UNKNOWN') & (full != state)).any(), 'non-monotone')
                    exceptions[key] = int(((legacy == 'PASS') &
                                           (decisions[prefix+'all_nearest'] != 'PASS')).sum())
                entries[key] = (before, state, all_rows, ids.size)
                entries[key+'_nearest'] = (before, legacy, all_rows, ids.size)
            print('scanned', name, flush=True)
    v3 = a['base']
    c17 = replay.load(scored, value.SCORED, 'decisions', ('single_H',))['single_H']
    for key, result in [('v3', v3), ('c17', c17)]:
        entries[key] = (result, result, all_rows, 0 if key == 'v3' else 1024*pred['H_request'].sum())
    sealed = d.seal(out/'decisions.npz', dict(v3=v3, c17=c17, **decisions))
    reduced = d.seal(out/'evidence.npz', measurements)
    _, gaps, _ = timed.truth(panel, a)
    scoring = d.seal(out/'scores.npz', dict(gaps=gaps))
    table = score(entries, gaps, v3)
    dump(out/'done.json', dict(inputs=[stress.PANEL, value.SCORED, LEARN, expiry.SOURCE, NEW],
                               requests=request, evidence=reduced, decisions=sealed, scores=scoring,
                               summary=dump(out/'summary.json', dict(policies=table, delays=DELAYS,
                                                                    nearest_exceptions=exceptions))))


if __name__ == '__main__':
    run(*map(Path, sys.argv[1:]))

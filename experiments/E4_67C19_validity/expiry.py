"""C19-E2. Test explicit, action-specific surface and nonpenetration deadlines."""
from functools import lru_cache
from pathlib import Path
import sys

import numpy as np

from wms.arrival_certificate import TimedProof, extremum, piecewise
from wms.safemove import require
from wms.spatial import Body, EPS
from experiments.E4_67C11_value.intake import dump
from experiments.E4_67C11_value.panels import check
from experiments.E4_67C16_value import controlled as d
from experiments.E4_67C17_intent import replay
from experiments.E4_67C18_validity import clearance, stress, timed
from . import value

SOURCE = '6b2ef489d23809a7c8fb16055e01edfbbd1964be7a2e8a202740f1622124a360'
V = .1
AGES = (0., 1/6, 2/3, 7/6)
MAX_AGE = AGES[-1]
HALF = np.hypot(.0025, .0025)
FREE = clearance.LIMIT+HALF+timed.ERR
CAMERA = np.array([0., -.3])
SIZES = (1, 4, 16)


def costs(x, b, length, rate):
    exact, t = extremum(x, b, length, rate)
    values = [piecewise(x, b, length, rate, n) for n in SIZES] + [exact]
    direction = -1. if rate > 0 else 1.
    require(np.all(direction*np.diff(values, axis=0) >= -1.e-12), 'time enclosure')
    for n, approx in zip(SIZES, values[:-1], strict=True):
        require(np.all(np.abs(approx-exact) <= abs(rate)/n+1.e-12), 'endpoint error')
    return np.stack(values), t


@lru_cache(1)
def masks():
    """Local axial coordinate grid. Unmodelled centers are out of reach at all test ages."""
    bound = FREE+V*(1+MAX_AGE)
    x, b = np.meshgrid(np.arange(-90, 251)*.005, np.arange(-90, 91)*.005)
    keep = np.hypot(x-x.clip(0., .8), b) <= bound
    x, b = x[keep], b[keep]
    require(bound < .445, 'coverage')
    deadlines, stationary = [], []
    for length in d.LENGTHS:
        c, _ = costs(x, b, length, -V)
        deadlines.append((c-FREE)/V)
        stationary.append(extremum(x, b, length, 0.)[0]-FREE)
    return x, b, np.stack(deadlines), np.stack(stationary)


def rays(xyz):
    delta = xyz[:, :2]-CAMERA
    theta = np.arctan2(delta[:, 0], delta[:, 1])
    order = theta.argsort()
    dist = np.linalg.norm(delta, axis=-1)
    require(dist.min() > .05 and np.all(np.abs(theta) < np.pi/2)
            and np.all(np.abs(xyz[:, 2]-1.) < Body.half), 'ray geometry')
    return theta[order], (delta/dist[:, None])[order], dist[order]-clearance.GUARD


def possible(axis, scan):
    x, b = masks()[:2]
    delta = x[:, None]*axis+b[:, None]*np.array([-axis[1], axis[0]])-CAMERA
    theta, unit, dist = scan
    j = np.searchsorted((theta[:-1]+theta[1:])/2, np.arctan2(delta[:, 0], delta[:, 1]))
    direction = unit[j]
    hit = np.clip((delta*direction).sum(1), 0., dist[j])
    gap = np.linalg.norm(delta-hit[:, None]*direction, axis=1)
    return (delta[:, 1] <= 0.) | (gap+HALF >= clearance.RADIUS-clearance.GUARD)


def limits(axis, xyz):
    scan = rays(xyz)
    active = possible(axis, scan)
    require(active.any(), 'uncovered grid behind camera')
    _, _, deadlines, stationary = masks()
    free = deadlines[:, :, active].min(-1)
    clear = stationary[:, active].min(-1) > 0.
    x = xyz[:, :2] @ axis
    b = np.hypot(xyz[:, :2] @ np.array([-axis[1], axis[0]]),
                 np.maximum(abs(xyz[:, 2]-1.)-Body.half, 0.))
    surface, blocked = [], []
    for length in d.LENGTHS:
        cost, _ = costs(x, b, length, V)
        surface.append((timed.R-cost.min(-1))/V)
        blocked.append(extremum(x, b, length, 0.)[0].min() < timed.R)
    hit = np.stack(surface)
    require(not (np.asarray(blocked) & clear).any(), 'contradictory static proof')
    require(not ((hit > 0.) & (free > 0.)).any(), 'contradictory timing')
    return hit, free, np.where(blocked, 'REJECT', np.where(clear, 'PASS', 'UNKNOWN'))


def evaluate_sensor(data, name):
    frames = data['narrow' if name == 'narrow' else 'wide']
    edge = np.arctan(415.5/d.K[0, 0])
    all_hits, all_free, old, widths = [], [], [], []
    for xyz, axes in zip(frames, data['axes'], strict=True):
        if name == 'cropped':
            delta = xyz[:, :2]-CAMERA
            xyz = xyz[np.abs(np.arctan2(delta[:, 0], delta[:, 1])) <= edge+1e-10]
        theta = rays(xyz)[0]
        widths.append(len(xyz))
        bound = (.3*np.sin(theta[-1])-.199)/V
        pair = [limits(axis, xyz) for axis in axes]
        hits, free, static = map(np.stack, zip(*pair, strict=True))
        require(free.max() <= bound+1.e-8, 'unobserved tangent region')
        all_hits.append(hits)
        all_free.append(free)
        old.append(static)
    require(len(set(widths)) == 1, 'scanning geometry')
    return np.stack(all_hits), np.stack(all_free), np.stack(old), widths[0]


def decide(hits, free, age):
    require(not ((hits > age) & (free > age)).any(), 'overlap')
    return np.where(hits > age, 'REJECT', np.where(free > age, 'PASS', 'UNKNOWN'))


def verify_records(hits, free, decisions, name):
    for i, side, k in np.ndindex(hits.shape[:-1]):
        address = (side, d.LENGTHS[k])
        rec = TimedProof(f'{name}-{i}', address, V, 0., MAX_AGE,
                         hits[i, side, k, -1], free[i, side, k, -1])
        for j, age in enumerate(AGES):
            require(rec.read(address, age, V, persists=True, no_birth=True)
                    == decisions[j, i, side, k, -1], 'compressed deadline')
        require(rec.read(address, 0., None, persists=True, no_birth=True) == 'UNKNOWN',
                'unbounded speed')


def main(out, source, folder, scored):
    require(check(source, SOURCE)['parent'] == stress.PANEL, 'C18 sensor')
    data = replay.load(source, SOURCE, 'measurement')
    a = replay.load(scored, value.SCORED, 'observed', ('axes', 'ids', 'pose'))
    require(np.array_equal(data['axes'], a['axes']), 'action binding')
    predicted, widths = {}, {}
    for name in ('narrow', 'wide', 'cropped'):
        hits, free, static, widths[name] = evaluate_sensor(data, name)
        chosen = np.stack([decide(hits, free, age) for age in AGES])
        require(not ((chosen[1:] != 'UNKNOWN') & (chosen[1:] != chosen[:-1])).any(),
                'age nesting')
        require(not ((chosen[..., :-1] != 'UNKNOWN') &
                     (chosen[..., :-1] != chosen[..., 1:])).any(), 'time nesting')
        verify_records(hits, free, chosen, name)
        for key, x in dict(hit=hits, free=free, static=static, decisions=chosen).items():
            predicted[name+'_'+key] = x
        print(name, widths[name], flush=True)
    sealed = d.seal(out/'estimates.npz', predicted)
    _, gaps, _ = timed.truth(folder, a)
    summary = dict(widths=widths, ages=AGES, policies={})
    for j, world in enumerate(timed.SCENARIOS):
        gap = gaps[:, j].reshape(108, 2, 3)
        y = np.where(gap < -EPS, 'PENETRATION', np.where(gap > EPS, 'FREE', 'CONTACT'))
        unknown = np.full(y.shape, 'UNKNOWN')
        rows = {'no_bound': clearance.metrics(y, unknown, unknown)}
        for name in widths:
            static = predicted[name+'_static']
            rows[name+'_static'] = clearance.metrics(y, unknown, static)
            if world == 'fixed':
                require(rows[name+'_static']['unsafe'] == rows[name+'_static']['normal_reject'] == 0,
                        'wrong static proof')
            for s, choices in enumerate(predicted[name+'_decisions']):
                for key, response in zip(('1', '4', '16', 'exact', 'surface'),
                                         [*np.moveaxis(choices, -1, 0),
                                          np.where(choices[..., -1] == 'REJECT', 'REJECT', 'UNKNOWN')],
                                         strict=True):
                    row = clearance.metrics(y, unknown, response)
                    require(row['unsafe'] == row['normal_reject'] == 0, 'wrong bounded proof')
                    rows[f'{name}_{s}_{key}'] = row
        summary['policies'][world] = rows
    dump(out/'done.json', dict(source=SOURCE, parent=stress.PANEL, measured=value.SCORED,
                               estimates=sealed, summary=dump(out/'summary.json', summary)))


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))

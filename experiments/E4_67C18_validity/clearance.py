"""C18-G. Conditional nonpenetration proof for registered extruded obstacles only."""
from functools import lru_cache
import json
from pathlib import Path
import sys

import numpy as np

from wms.safemove import require
from wms.spatial import Body, EPS, distances
from experiments.E4_67C11_value.intake import dump
from experiments.E4_67C11_value.panels import check
from experiments.E4_67C11_value.ray_extract import _npz, _checked
from experiments.E4_67C16_value import controlled as d
from experiments.E4_67C17_intent import replay
from . import stress

RADIUS = .008
GUARD = 1.e-6
LIMIT = Body.radius - EPS + RADIUS
STEP = .005
SENSORS = dict(full=(832, 480, 239, 1), half=(832, 480, 239, 2),
               quarter=(832, 480, 239, 4), low=(80, 60, 29, 1))


@lru_cache(24)
def cover(axis, length):
    """Every possible center lies in at least one retained box. World coordinates."""
    require(abs(np.linalg.norm(axis)-1.) < 1e-10 and length in d.LENGTHS, 'motion basis')
    s, t = [np.linspace(-LIMIT, b+LIMIT, int(np.ceil((b+2*LIMIT)/STEP))+1)
            for b in (length, 0.)]
    h = np.hypot(np.diff(s).max(), np.diff(t).max())/2
    x, y = np.meshgrid((s[:-1]+s[1:])/2, (t[:-1]+t[1:])/2)
    keep = np.hypot(x-np.clip(x, 0., length), y) <= LIMIT+h+1e-10
    u, v = axis
    return (u*x[keep]-v*y[keep], v*x[keep]+u*y[keep]+.3, h)


def sample(width, height, line, stride, depth):
    col = np.arange(0, width, stride)
    require(depth.shape == (width,) and np.isfinite(depth).all() and depth.min() > .05
            and depth.max() <= 3.3+1e-8, 'controlled range')
    fx = d.K[0, 0]*width/832
    slopes = (col+.5-width/2)/fx
    tilt = (height/2-line-.5)/(d.K[1, 1]*height/480)
    values = depth[col]
    xyz = np.column_stack((slopes*values, values-.3, 1.+tilt*values))
    require((xyz[:, 2] <= 1.031).all() and (xyz[:, 2] >= 1.).all(), 'extrusion')
    return slopes, values, xyz


def assess(sensor, depth, axis, length):
    slope, values, xyz = sample(*sensor, depth)
    gap = distances(xyz, d.path(np.asarray(axis), length), Body.half)-Body.radius
    hit = gap.min() < -EPS-GUARD
    x, y, h = cover(tuple(axis), length)
    # Nearest projected column in the actually acquired set. A short occluded
    # segment can only make this sufficient test more conservative.
    k = np.rint((x/y-slope[0])/(slope[1]-slope[0])).astype(int).clip(0, len(slope)-1)
    a = slope[k]
    z = np.clip((x*a+y)/(1.+a*a), 0., values[k]-GUARD)
    excluded = np.hypot(x-a*z, y-z)+h < RADIUS-GUARD
    unknown = int((~excluded).sum())
    require(not (hit and unknown == 0), 'contradictory physical witnesses')
    status = 'PENETRATION' if hit else 'UNKNOWN' if unknown else 'NONPENETRATION'
    return status, unknown, len(k), int(gap.argmin())


def prompts(a, pred):
    base = a['base']
    require(np.isin(base, d.OUTCOMES).all(), 'V3')
    p = dict(always=np.ones_like(base, bool), pass_only=base == 'PASS')
    for name in ('H', 'E', 'opposite_H'):
        p[name] = (pred[name+'_request'] | (base == 'UNKNOWN')
                   | ((base == 'REJECT') & ~pred[name+'_alert']))
    return p


def decide(base, response, mask, share):
    require(response.shape == mask.shape == base.shape and mask.dtype == bool and
            np.isin(response, ['PENETRATION', 'NONPENETRATION', 'UNKNOWN']).all(),
            'review states')
    selected = np.broadcast_to(mask.any((1, 2))[:, None, None], mask.shape) if share else mask
    result = np.where(response == 'PENETRATION', 'REJECT',
                      np.where(response == 'NONPENETRATION', 'PASS', 'UNKNOWN'))
    return np.where(selected & (result != 'UNKNOWN'), result, base)


def metrics(y, base, final):
    danger, ok = y == 'PENETRATION', y != 'PENETRATION'
    passed, rejected = final == 'PASS', final == 'REJECT'
    return dict(unsafe=int((passed & danger).sum()), normal_pass=int((passed & ok).sum()),
                normal_reject=int((rejected & ok).sum()), unresolved=int((final == 'UNKNOWN').sum()),
                fixes=int((danger & (base == 'PASS') & rejected).sum()),
                recovered=int((ok & (base == 'REJECT') & passed).sum()),
                solved=int(((base == 'UNKNOWN') & (final != 'UNKNOWN')).sum()),
                table={label+'_'+v: int(((y == label) & (final == v)).sum())
                       for label in d.Y for v in d.OUTCOMES})


def read(folder, a):
    _, _, records = stress.inputs(folder)
    raw = {k: [] for k in SENSORS}
    camera = np.array([[1., 0., 0., 0.], [0., 0., 1., -.3],
                       [0., -1., 0., 1.], [0., 0., 0., 1.]])
    for i, r in enumerate(records):
        require(np.allclose(a['pose'][i], camera, rtol=0., atol=1e-10), 'camera')
        high = _npz(folder/f'new{i:03d}.npz', r['audit'], ('fresh',))['fresh']
        low = _npz(folder/f'{i:03d}.npz', r['obs'], ('dep', 'old', 'loc', 'axes'))['dep'][8]
        for name, sensor in SENSORS.items():
            row = (low if name == 'low' else high)[sensor[2]]
            raw[name].append([[assess(sensor, row, s, length) for length in d.LENGTHS]
                              for s in a['axes'][i]])
    return {k: np.array(v, dtype=[('response', 'U16'), ('uncovered', int),
                                  ('cells', int), ('rank', int)]) for k, v in raw.items()}


def main(out, folder, scored, pin):
    meta = check(scored, pin)
    require(meta['source'] == stress.PANEL, 'same controlled histories')
    a = replay.load(scored, pin, 'observed')
    base = a['base']
    pred = replay.load(scored, pin, 'requests')
    masks = prompts(a, pred)
    p1 = d.seal(out/'masks.npz', masks)
    data = read(folder, a)
    p2 = d.seal(out/'measurements.npz', data)
    frozen = dict(V3=base)
    for sensor, block in data.items():
        response = block['response']
        frozen[sensor+'_only'] = decide(np.full(base.shape, 'UNKNOWN'), response, masks['always'], False)
        frozen[sensor+'_hit'] = np.where(response == 'PENETRATION', 'REJECT', base)
        for name, mask in masks.items():
            for share in (False, True):
                k = sensor+'_'+name+('_shared' if share else '_single')
                frozen[k] = decide(base, response, mask, share)
    p3 = d.seal(out/'decisions.npz', frozen)
    truth = json.loads(_checked(folder/'truth.json', check(folder, stress.PANEL)['truth']))
    y = np.asarray([r['y'] for r in truth])
    rows = {name: metrics(y, base, v) for name, v in frozen.items()}
    costs = {}
    for name, mask in masks.items():
        costs[name] = dict(single=int(mask.sum()), shared=int(mask.any((1, 2)).sum()))
    proof = {}
    for sensor, block in data.items():
        r = block['response']
        require(not ((r == 'PENETRATION') & (y != 'PENETRATION')).any() and
                not ((r == 'NONPENETRATION') & (y == 'PENETRATION')).any(), 'false proof')
        width, _, _, stride = SENSORS[sensor]
        proof[sensor] = dict(samples=len(range(0, width, stride)),
                             candidate_boxes=int(block['cells'].sum()),
                             unexcluded=int(block['uncovered'].sum()))
        for name, mask in masks.items():
            for share in (False, True):
                tag = '_shared' if share else '_single'
                opportunity = frozen[sensor+'_always'+tag]
                probs = mask.mean() if not share else mask.any((1, 2)).mean()
                if not share:
                    probs = mask.mean(0, keepdims=True)
                for k, select in [('correct', (base == 'PASS') & (opportunity == 'REJECT')),
                                  ('recover', (base == 'REJECT') & (opportunity == 'PASS')),
                                  ('resolve', (base == 'UNKNOWN') & (opportunity != 'UNKNOWN'))]:
                    rows[sensor+'_'+name+tag]['random_'+k] = float((select*probs).sum())
    dump(out/'done.json', dict(parent=pin, panel=stress.PANEL, masks=p1,
                               measurements=p2, decisions=p3,
                               summary=dump(out/'summary.json', dict(rows=rows, costs=costs, proof=proof))))


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:4]), sys.argv[4])

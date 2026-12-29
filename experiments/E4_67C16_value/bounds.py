"""C16-G. Separate prior-address sufficiency from sensitivity to changes."""
import json
from pathlib import Path
import sys

import numpy as np

from wms.safemove import require
from experiments.E4_67C4_safety.witness import read_tile
from experiments.E4_67C11_value.intake import digest, dump, fingerprint
from experiments.E4_67C11_value.panels import check
from experiments.E4_67C11_value.ray_extract import _npz
from . import controlled as d, cheap as e

CONTROL = 'd9ec66d54d9f6cad4f2d7c0eb9574b1d032f9f2dd699f4c7c98f3a170a3943a9'
CHEAP = '4a9a2aa0b73e55e92f7ddb6fffa1dc43e8902f8d5e8450894e3ebdd1e5cd617d'


def fixed(top):
    """Indices in a geometric tie, resolving equal distance by row-major ID."""
    require(top.dtype == bool and top.shape[-1] == 9 and top.any(-1).all(), 'empty tie')
    grid = np.stack([d.DX, d.DY], -1)
    dist = ((grid[:, None]-grid[None])**2).sum(-1)
    return np.argmin(np.where(top[..., None, :], dist, 100), axis=-1)


def compare(payoff):
    """[history,side,block]. A fixed absolute address across 7 variants vs per-variant."""
    require(payoff.shape[1:] == (2, 9) and len(payoff) % 7 == 0, 'layout schedule')
    layout = payoff.reshape(-1, 7, 2, 9)
    result = {}
    for name, v in (('one', layout.reshape(-1, 7, 1, 18)), ('both', layout)):
        prior = v.sum(1).max(-1).sum(1)
        adaptive = v.max(-1).sum((1, 2))
        require((adaptive >= prior).all(), 'oracle nesting')
        result[name] = dict(prior=int(prior.sum()), adaptive=int(adaptive.sum()),
                            prior_by_layout=prior.tolist(), gain_by_layout=(adaptive-prior).tolist())
    return result


def request(panel, addr):
    batch = []
    for i, side in enumerate(addr['side']):
        a = panel.numeric(f'{i:03d}.npz', ('dep', 'old', 'axes', 'loc'))
        cam = panel.numeric(f'numeric/{i:03d}.npz', ('rgb', 'camera_cv', 'K_rgb', 't_s'))
        signature = fingerprint(dict(rgb=cam['rgb'][:7], depth=a['dep'][:7], old=a['old'],
                                     axes=a['axes'], loc=a['loc'], poses=cam['camera_cv'],
                                     K=cam['K_rgb'], time=cam['t_s']))
        ids = np.stack([d.slate(k) for k in a['loc']])
        require(np.array_equal(addr['ids'][i], ids[side])
                and np.array_equal(addr['pose'][i], cam['camera_cv'][8])
                and np.array_equal(addr['axis'][i], a['axes'][side]), 'D alignment')
        tie = e.tied(addr['coarse'][i, 0], addr['base'][i, side] == 'PASS')
        batch.append(dict(ids=ids, axes=a['axes'], pose=cam['camera_cv'][8],
                          signature=signature, top=tie, position=fixed(tie)))
    x = {k: np.stack([r[k] for r in batch]) for k in batch[0]}
    signatures = x['signature'].reshape(24, 7)
    require((signatures == signatures[:, :1]).all() and len(np.unique(signatures)) == 24,
            'shared prefixes')
    require(np.array_equal(addr['picks'][:, d.METHODS.index('geometry')],
                           addr['ids'][np.arange(d.N), x['position'][:, 4]]), 'tie baseline')
    return x


def observe(panel, x):
    counts = np.empty((d.N, 2, 9, 3), int)
    for i in range(d.N):
        frame = panel.numeric(f'new{i:03d}.npz', ('fresh',))['fresh']
        require(frame.shape == (480, 832) and np.isfinite(frame).all() and frame.min() > 0,
                'fresh frame')
        for s in range(2):
            for j, u in enumerate(x['ids'][i, s]):
                r = read_tile(frame, u, x['pose'][i], x['axes'][i, s])
                counts[i, s, j] = r['count']
    return counts


def analyze(a, y, x, counts):
    truth, base, side = y['truth'], a['base'], a['side']
    danger = truth == 'PENETRATION'
    missed = danger & (base == 'PASS')
    require(missed.sum() == 28 and danger.sum() == 396
            and np.array_equal(y['group'], np.arange(d.N)//7), 'denominators')
    hits = counts > 0
    pay = {k: (hits & mask[:, :, None]).sum(-1)
           for k, mask in [('miss', missed), ('danger', danger), ('harm', ~danger)]}
    stats = {k: compare(v) for k, v in pay.items()}
    rows = np.arange(d.N)
    top = x['top']
    fixed_scores, random = {}, {}
    for k, v in pay.items():
        w = v[rows, side]
        fixed_scores[k] = np.take_along_axis(w, x['position'], axis=-1).sum(0).tolist()
        random[k] = float(((w*top).sum(1)/top.sum(1)).sum())
    require(fixed_scores['miss'][4] == 24, 'D geometry')
    return dict(bounds=stats, fixed=fixed_scores, uniform=random, signals=28,
                cost=dict(oracle_per_history=18, fixed_per_history=1),
                joint_informative_layouts=int(np.count_nonzero(stats['miss']['one']['gain_by_layout'])))


def main(out, root, control, pin, cheap, ref):
    require(pin == CONTROL and ref == CHEAP, 'input pins')
    meta = check(control, pin)
    early = _npz(control/'addresses.npz', meta['addresses'], e.ADDRESS)
    panel, geo = d.Archive(root, 'panel'), d.Archive(root, 'geo')
    x = request(panel, early)
    first = d.seal(out/'schedule.npz', x)
    counts = observe(panel, x)
    second = d.seal(out/'measurements.npz', dict(counts=counts))
    archive = check(cheap, ref)
    measured = _npz(cheap/'scan.npz', archive['scan'], ('count', 'gap', 'pixel', 'top'))
    require(archive['D'] == pin and np.array_equal(measured['top'], x['top'])
            and np.array_equal(counts[np.arange(d.N), early['side']], measured['count']),
            'prior scan')
    r = _npz(control/'decisions.npz', meta['decisions'], e.REPLY)
    y = d.labels(panel, geo, d.Archive(root, 'audit'), early, r)
    center = np.array([[v['count'] for v in row['tiles']] for row in json.loads(geo.read('labels.json'))])
    require(np.array_equal(center, counts[:, :, 4]), 'both center tiles')
    report = analyze(early, y, x, counts)
    dump(out/'done.json', dict(script=digest(__file__), control=pin, cheap=ref, parents=d.RUNS,
                               schedule=first, measurements=second, summary=dump(out/'summary.json', report)))


if __name__ == '__main__':
    main(*(s if j in (3, 5) else Path(s) for j, s in enumerate(sys.argv[1:])))

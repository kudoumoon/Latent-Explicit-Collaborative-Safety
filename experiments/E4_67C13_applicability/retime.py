"""C13-F. Blind early-minus-late query response, frozen C11-D2 and C13-B2."""
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
from pathlib import Path
import sys

import numpy as np

from wms.safemove import require
from experiments.E4_67C11_value import ray, ray_extract as src
from experiments.E4_67C11_value.intake import digest, dump
from experiments.E4_67C11_value.panels import check, A0
from experiments.E4_67C11_value.risk_dot import accumulate
from . import content, likelihood as ll, motion

RAYS = ('position', 'last_position', 'last_depth', 'depth')
WIDTHS = dict(action=7, past=204, rays=sum(src.BLOCKS[k] for k in RAYS),
              **motion.BLOCKS, **content.BLOCKS)
WIDTHS.update({f'pool_{s}': 144 for s in content.SEEDS})
DESIGNS = {f'{m}_{name}': cols for m in ll.MODES for name, cols in ll.variants()}


def addresses(K_rgb, camera_cv, t_s, actions_m, sign):
    """Re-use C11 projection with a different body position at each fixed clock."""
    require(sign in (-1, 0, 1), 'C13-F schedule')
    k, pose, time, a = (np.asarray(x, dtype=np.float64)
                        for x in (K_rgb, camera_cv, t_s, actions_m))
    t = np.asarray(ray.ARRIVALS)[:, None, None, None]
    s = (time[::4]-time[-1])[:, None]
    v = np.asarray(ray.VELOCITIES)[:, None, :]
    progress = t + sign*np.sin(np.pi*t)**2/(2*np.pi)
    probe = progress*a[:, None, None, None, :] + (s-t)*v
    inverse = np.linalg.inv(pose[::4])
    local = np.einsum('tij,...tj->...ti', inverse[:, :3, :3], probe) + inverse[:, :3, 3]
    require(np.isfinite(local).all(), 'C13-F projection')
    z = local[..., 2]
    front = z > .05

    def pixel(axis):
        q = np.divide(local[..., axis], z, where=front, out=np.zeros_like(z))
        return np.rint(k[axis, axis]*q+k[axis, 2])

    u, w = pixel(0), pixel(1)
    seen = front & (u >= 0) & (u < ray.WIDTH) & (w >= 0) & (w < ray.HEIGHT)
    row, col = (np.where(seen, x, -1).astype(np.int32) for x in (w, u))
    return ray.Rays(row, col, z, seen)


def query(r, maps, depth):
    x = content._query(r, maps)
    for seed in content.SEEDS:
        h = x[f'H_{seed}'].reshape(len(r.row), 2, 9, 2, 16)
        x[f'pool_{seed}'] = h.mean((1, 3)).reshape(len(r.row), -1)
    d = ray.features(r, depth_m=depth)
    x['rays'] = np.concatenate([d[k] for k in RAYS], -1)
    require(set(x) == set(WIDTHS)-{'action', 'past', 'static', 'velocity'} and
            all(v.shape == (len(r.row), WIDTHS[k]) and v.dtype == np.float64 and
                np.isfinite(v).all() for k, v in x.items()), 'C13-F query schema')
    return x


def readout(delta, weights, g):
    """Means, intercepts and all unchanged columns cancel in the paired contrast."""
    scores = {'G': accumulate(delta['rays'][None], g[1+211:], 0.)[0]}
    scaled = {k: (v * weights['scale_'+k][1])[None] for k, v in delta.items()}
    for key, cols in DESIGNS.items():
        if 'position' not in cols:
            continue
        w = weights[key]
        i = 1
        terms = {}
        for name in cols:
            j = i+WIDTHS[name]
            if name in scaled:
                terms[name] = accumulate(scaled[name], w[i:j], 0.)[0]
            i = j
        require(i == len(w), 'C13-F design '+key)
        scores[key] = sum(terms.values())
        if cols[-1] not in ('position', 'velocity'):
            scores['only_'+key] = terms[cols[-1]]
    return scores


def init(writer, weights, g):
    global NETS, WEIGHTS, G
    src._worker_init()
    NETS = content.load_weights(writer)
    WEIGHTS, G = weights, g


def one(args):
    import torch

    job, bank, b_pin, rays, d_pin = args
    p = job.key+'.npz'
    geo = src._npz(job.prep/'geo'/p, job.geo, (*src.CAL, 'depth_m', 'actions_m'))
    vision = src._npz(job.prep/'vision'/p, job.vision, (*src.CAL, 'rgb'))
    rgb = vision.pop('rgb')
    a = geo['actions_m']
    src._canonical(a)
    bank_row = src._npz(bank/p, b_pin, ('actions', *motion.BLOCKS, *content.BLOCKS))
    d = src.read_one(rays, job.key, d_pin)
    require(rgb.shape == (49, ray.HEIGHT, ray.WIDTH, 3) and rgb.dtype == np.uint8
            and all(np.array_equal(geo[k], vision[k]) for k in src.CAL)
            and all(np.array_equal(a, row['actions']) for row in (bank_row, d)),
            'C13-F registration '+job.key)
    packet = src._state(job, vision['K_rgb'])
    packet['rgb'] = torch.from_numpy(rgb)
    maps = content._maps(NETS, packet)

    reference = ray.addresses(**vision, actions_m=a)
    uniform = addresses(**vision, actions_m=a, sign=0)
    require(all(np.array_equal(v, getattr(uniform, k)) for k, v in vars(reference).items()),
            'C13-F uniform addresses '+job.key)
    x = query(uniform, maps, geo['depth_m'])
    require(np.array_equal(x['rays'], np.concatenate([d[k] for k in RAYS], -1))
            and all(np.array_equal(x[k], bank_row[k]) for k in content.BLOCKS),
            'C13-F uniform D0/B1 '+job.key)

    def altered(sign):
        r = addresses(**vision, actions_m=a, sign=sign)
        require(all(np.array_equal(v[:, -1], getattr(r, k)[:, -1])
                    for k, v in vars(reference).items()), 'C13-F endpoint')
        return query(r, maps, geo['depth_m'])

    early, late = altered(1), altered(-1)
    delta = {k: early[k]-late[k] for k in x}
    require(all(not v[~a.any(axis=1)].any() for v in delta.values()), 'C13-F STOP')
    return job.key, readout(delta, WEIGHTS, G)


def main(out, prep, pilot, full, writer, bank, bank_sha, fit, fit_sha, rays, model):
    _, jobs = content.admission(prep, pilot, full)
    b, f = check(bank, bank_sha), check(fit, fit_sha)
    d, m = check(rays, ll.D0), check(model, ll.D2)
    require(b['pins'] == d['inputs'] == src.PINS and b['writer'] == ll.B4
            and tuple(b['records']) == tuple(d['records']) == src.KEYS
            and d['a0'] == A0 and digest(rays/'addresses.json') == d['addresses']
            and m['native'] and m['origin'] == ll.D0
            and (f['bank'], f['rays'], f['model']) == (bank_sha, ll.D0, ll.D2),
            'C13-F upstream')
    stats = json.loads(src._checked(fit/'fits.json', f['audit']))['stats']
    require({k: v['inputs'] for k, v in stats.items()} == DESIGNS, 'C13-F B2 columns')
    keys = [*DESIGNS, *('scale_'+k for k in WIDTHS)]
    weights = src._npz(fit/'weights.npz', f['weights'], keys)
    g = src._npz(model/'G.npz', m['methods']['G']['scores'],
                 ('absolute', 'absolute_weight', 'relative', 'relative_weight'))['absolute_weight']
    require(g.shape == (1+211+WIDTHS['rays'],)
            and all(weights['scale_'+k].shape == (2, n) for k, n in WIDTHS.items())
            and all(w.dtype == np.float64 and np.isfinite(w).all() for w in [g, *weights.values()]),
            'C13-F coefficients')
    tasks = [(j, bank, b['records'][j.key][0], rays, d['records'][j.key])
             for j in jobs[ll.TRAIN:]]
    rows = []
    with ProcessPoolExecutor(4, mp_context=mp.get_context('spawn'), initializer=init,
                             initargs=(writer, weights, g)) as pool:
        for expected, (key, scores) in zip(src.KEYS[ll.TRAIN:], pool.map(one, tasks), strict=True):
            require(key == expected, 'C13-F order')
            rows.append(scores)
            if len(rows) % 10 == 0:
                print(len(rows), flush=True)
    scores = {k: np.stack([r[k] for r in rows]) for k in rows[0]}
    require(len(scores) == 53 and all(r.keys() == scores.keys() for r in rows)
            and all(v.shape == (90, 34) and np.isfinite(v).all() for v in scores.values()),
            'C13-F predictions')
    with (out/'delta.npz').open('xb') as file:
        np.savez(file, **scores)
    dump(out/'done.json', dict(delta=digest(out/'delta.npz'), fit=fit_sha, bank=bank_sha,
                               rays=ll.D0, model=ll.D2, writer=ll.B4, pins=src.PINS,
                               contrast='early-minus-late', uniform_verified=len(rows)))


if __name__ == '__main__':
    main(*(s if i in (6, 8) else Path(s) for i, s in enumerate(sys.argv[1:])))

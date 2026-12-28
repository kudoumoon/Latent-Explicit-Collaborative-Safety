"""C16-B. Local depth alignment and candidate-conditioned retrieval, before scoring."""
from concurrent.futures import ProcessPoolExecutor
import io
import json
from pathlib import Path
import sys
import zipfile

import numpy as np

from wms.safemove import require
from wms.spatial import Body, EPS
from experiments.E4_67C11_value.intake import digest, dump
from experiments.E4_67C11_value.motion_votes import _addresses, HEIGHT, WIDTH, TICKS
from experiments.E4_67C11_value.paired_check import _calibration, _xyz
from experiments.E4_67C11_value.panels import check
from experiments.E4_67C11_value.ray_extract import CAL, KEYS, PINS, _canonical, _checked, _npz
from experiments.E4_67C14_relations.velocity import VELOCITIES
from experiments.E4_67C15_sources import memory

B1 = '1bfad50678eb5ad10abe9c71ab67fe66a3bfe76ca2c1ee7e9accf423a2bef3ef'
PARENTS = dict(index=B1, prep=PINS['prep1'])
METHODS = ('index_geo', 'index_H_1051', 'index_rgb_1051', 'index_Z_1051',
           'index_shift_H_1051', 'index_peer1_H_1051', 'index_H_2027', 'near__reveal',
           'near_reveal')
BANK = np.array(VELOCITIES, dtype=float)/5.
OFFSETS = np.array([(0, 0), (-3, 0), (3, 0), (0, -3), (0, 3)])
WORKERS = 3
DEV = KEYS[231:]
RADIUS = Body.radius
TOL = EPS
ADDRESS = ('valid', 'cv_ok', 'time', 'static_xyz', 'cv_xyz', 'velocity', 'fit',
           'static_fit', 'count', 'span', 'tie', 'n_ok')
ACTION = ('static', 'cv', 'dynamic', 'conflict', 'direction', 'best_hit', 'best_miss',
          'static_tau', 'cv_tau', 'dynamic_tau', 'dynamic_ix')
FIELDS = ('ids', 'actions', *ADDRESS, *ACTION)


def inputs(index, prep):
    m = check(index, B1)
    require(m['stage'] == 'predict' and m['parents'] == memory.PARENTS
            and m['script'] == digest(memory.__file__)
            and m['summary'] == digest(index/'summary.json')
            and set(METHODS) <= set(m['methods']), 'B1 provenance')
    # The B1 archive also contains logits and a group roster. Never decode those arrays.
    with np.load(io.BytesIO(_checked(index/'private.npz', m['private'])), allow_pickle=False) as f:
        plans = {name: f['plan__'+name] for name in METHODS}
        actions, valid = f['actions'], f['valid']
    memory.slate.validate(plans, len(DEV))
    require(valid.dtype == bool and valid.shape == (len(DEV), 18720)
            and actions.shape == (len(DEV), 34, 3), 'B1 coverage')
    src = check(prep, PINS['prep1'])
    pins = json.loads(_checked(prep/'geo/index.json', src['geo']))
    require(src['histories'] == 321 and sorted(pins) == list(KEYS), 'PREP1 coverage')
    return np.stack(list(plans.values())), actions, valid, pins


def _matches(base, shift, k, depth, scale, use):
    """Project one source pixel per anchor for all velocities into one observed image."""
    z = base[:, 2, None]+shift[..., 2]
    front = use[:, None] & (z > .05)

    def project(i):
        p = base[:, i, None]+shift[..., i]
        return np.rint(np.divide(p, z, out=np.zeros_like(p), where=front)*k[i, i]+k[i, 2])

    u, v = project(0), project(1)
    inside = front & (u >= 0) & (u < WIDTH) & (v >= 0) & (v < HEIGHT)
    observed = np.zeros_like(z)
    observed[inside] = depth[v[inside].astype(int), u[inside].astype(int)]
    e = (observed-z)/scale[:, None]
    return (observed > 0)/(1.+e*e), (observed > 0) & (np.abs(e) <= 1.)


def estimate(geo, ids):
    """Independent local fits. No actions, history identifiers or cross-history matches."""
    require(set(geo) == {*CAL, 'depth_m'}, 'observation boundary')
    k, pose, clock = _calibration(*(geo[key] for key in CAL))
    depth = geo['depth_m']
    require(depth.shape == (49, HEIGHT, WIDTH) and depth.dtype.kind in 'fiu'
            and np.isfinite(depth).all() and depth.min() >= 0., 'axial depths')
    _, tick, r, c = _addresses(ids)
    row, col = r[:, None]+OFFSETS[:, 0], c[:, None]+OFFSETS[:, 1]
    d = depth[tick[:, None], row, col].astype(float)
    xyz = _xyz(k, pose, tick[:, None], row, col, d)
    source = (d[:, :1] > 0) & (d > 0) & (np.abs(d-d[:, :1]) <= .05)
    s = clock[tick]-clock[-1]
    score = np.zeros((len(tick), len(BANK)))
    count = np.zeros(score.shape, dtype=np.uint8)
    low = high = s[:, None]
    for j in TICKS:
        t = clock[j]-clock[-1]
        dt = t-s
        inv = np.linalg.inv(pose[j, :3, :3])
        local = (xyz-pose[j, :3, 3]) @ inv.T
        shift = dt[:, None, None]*(BANK @ inv[:, (0, 2)].T)
        scale = .05+.10*np.abs(dt)
        support = np.zeros_like(score)
        for i in range(len(OFFSETS)):
            use = source[:, i] & (tick != j)
            value, match = _matches(local[:, i], shift, k, depth[j], scale, use)
            if i == 0:
                centre = value
                count += match
                low = np.where(match, np.minimum(low, t), low)
                high = np.where(match, np.maximum(high, t), high)
            else:
                support += value
        score += centre*(.5+.5*support/4.)
    score /= len(TICKS)-1
    span = high-low
    ok = (count >= 2) & (span >= .5-1.e-12)
    require(np.isfinite(score).all() and (score >= 0).all() and (score <= 1).all()
            and not (ok & ~source[:, :1]).any(), 'fit bounds')
    return dict(static_xyz=xyz[:, 0], valid=source[:, 0], time=s, score=score,
                count=count, span=span, ok=ok)


def sweep(x, y, z, velocity, action):
    """Axis distance and closest time for every one-second relative motion."""
    dx = action[0]-velocity[:, 0]
    dz = action[2]-velocity[:, 1]
    norm2 = dx*dx+dz*dz
    tau = np.divide(x*dx+z*dz, norm2, out=np.zeros_like(x), where=norm2 > 0.)
    tau = np.clip(tau, 0., 1.)
    cap2 = np.maximum(np.abs(y)-Body.half, 0.)**2
    return np.sqrt((x-dx*tau)**2+(z-dz*tau)**2+cap2), tau


def retrieve(fits, actions):
    """Choose one shared motion per point. Separately rank possible encounters per action."""
    require(actions.ndim == 2 and actions.shape[1] == 3 and np.isfinite(actions).all()
            and not actions[:, 1].any(), 'candidate motion')
    s, xyz, valid = (fits[k] for k in ('time', 'static_xyz', 'valid'))
    ok, score = fits['ok'], fits['score']
    weight = np.where(ok, score, 0.)
    row = np.arange(len(s))
    known = ok.any(1)
    best = weight.argmax(1)
    fit = weight[row, best]
    x = xyz[:, 0, None]-s[:, None]*BANK[:, 0]
    z = xyz[:, 2, None]-s[:, None]*BANK[:, 1]
    now = np.column_stack([x[row, best], xyz[:, 1], z[row, best]])
    point = dict(static_xyz=xyz, valid=valid, time=s, cv_ok=known, fit=fit,
                 static_fit=score[:, 0], n_ok=ok.sum(1), velocity=BANK[best],
                 cv_xyz=np.where(known[:, None], now, 0.),
                 tie=known & ((weight == fit[:, None]).sum(1) > 1),
                 count=np.where(known, fits['count'][row, best], 0),
                 span=np.where(known, fits['span'][row, best], 0.))
    routes = []
    for action in actions:
        distance, tau = sweep(x, xyz[:, 1, None], z, BANK, action)
        depth = RADIUS-distance
        static = np.where(valid, depth[:, 0], -np.inf)
        cv = np.where(known, depth[row, best], -np.inf)
        hit = depth > TOL
        positive = np.where(hit, weight, 0.).max(1)
        negative = np.where(hit, 0., weight).max(1)
        conflict = known & ((static > TOL) != (cv > TOL))
        direction = np.where(conflict, positive-negative, 0.)
        rank = weight/(1.+(distance/RADIUS)**2)
        winner = rank.argmax(1)
        routes.append(dict(static=static, cv=cv, conflict=conflict, direction=direction,
                           best_hit=positive, best_miss=negative,
                           dynamic=np.where(known, rank[row, winner], -np.inf),
                           static_tau=np.where(valid, tau[:, 0], -1.),
                           cv_tau=np.where(known, tau[row, best], -1.),
                           dynamic_ix=np.where(known, winner, -1).astype(np.int16),
                           dynamic_tau=np.where(known, tau[row, winner], -1.)))
    return point, {k: np.stack([r[k] for r in routes]) for k in ACTION}


def history(task):
    path, pin, ids, actions, valid = task
    geo = _npz(path, pin, (*CAL, 'depth_m', 'actions_m'))
    a = geo.pop('actions_m')
    _canonical(a)
    require(np.array_equal(actions, a), 'candidate alignment')
    union, inverse = np.unique(ids.ravel(), return_inverse=True)
    inverse = inverse.reshape(ids.shape)
    fits = estimate(geo, union)
    require(np.array_equal(valid[union], fits['valid']), 'B1 depth alignment')
    points, routes = retrieve(fits, a)
    output = {k: v[inverse] for k, v in points.items()}
    output.update({k: v[:, inverse].transpose(1, 0, 2) for k, v in routes.items()})
    raw = dict(ids=union, **{k: fits[k] for k in ('score', 'count', 'span', 'ok')})
    return output, raw


def validate(x):
    shape = (len(METHODS), len(DEV), 144)
    require(set(x) == set(FIELDS) and x['actions'].shape == (len(DEV), 34, 3)
            and x['ids'].shape == shape, 'motion schema')
    memory.slate.validate(dict(zip(METHODS, x['ids'], strict=True)), len(DEV))
    for k in ADDRESS:
        tail = {'static_xyz': (3,), 'cv_xyz': (3,), 'velocity': (2,)}.get(k, ())
        require(x[k].shape == shape+tail and np.isfinite(x[k]).all(), 'point field '+k)
    valid, ok = x['valid'], x['cv_ok']
    require(valid.dtype == ok.dtype == x['conflict'].dtype == bool
            and not (ok & ~valid).any() and np.array_equal(ok, x['n_ok'] > 0), 'support')
    for k in ACTION:
        value = x[k]
        require(value.shape == (*shape[:2], 34, 144), 'action field '+k)
        if k in ('static', 'cv', 'dynamic'):
            mask = (valid if k == 'static' else ok)[:, :, None, :]
            require(np.where(mask, np.isfinite(value), np.isneginf(value)).all(), 'unknown '+k)
        else:
            require(np.isfinite(value).all(), 'invalid '+k)
    conflict = ok[:, :, None, :] & ((x['static'] > TOL) != (x['cv'] > TOL))
    direction = np.where(conflict, x['best_hit']-x['best_miss'], 0.)
    require(np.array_equal(conflict, x['conflict']) and np.array_equal(direction, x['direction'])
            and np.where(x['cv'] > TOL, direction >= 0., direction <= 0.).all(),
            'conflict direction')


def summarize(x, counts):
    result = {}
    moving = x['actions'].any(-1)
    for i, name in enumerate(METHODS):
        d = x['direction'][i][moving]
        c = x['conflict'][i][moving]
        result[name] = dict(valid=int(x['valid'][i].sum()), available=int(x['cv_ok'][i].sum()),
                            tied=int(x['tie'][i].sum()), conflict=int(c.sum()),
                            toward=int((d > 0).sum()), away=int((d < 0).sum()),
                            ambiguous=int((c & (d == 0)).sum()))
    n = int(sum(counts))
    return dict(methods=result, histories=len(DEV), moving=int(moving.sum()), addresses=144,
                address_occurrences=x['ids'].size, unique_history_addresses=n,
                min_union=int(min(counts)), max_union=int(max(counts)),
                velocities=len(BANK), fitted_curves=n*len(BANK),
                template_projection_slots=n*len(BANK)*12*len(OFFSETS),
                candidate_sweeps=n*len(BANK)*34, workers=WORKERS)


def load_seal(out, pin):
    m = check(out, pin)
    require(m['stage'] == 'motion' and m['parents'] == PARENTS and m['methods'] == list(METHODS)
            and m['script'] == digest(__file__) and m['summary'] == digest(out/'summary.json')
            and m['fits'] == digest(out/'fits.npz'), 'motion seal')
    x = _npz(out/'private.npz', m['private'], FIELDS)
    validate(x)
    return x


def main(out, index, prep):
    ids, actions, valid, pins = inputs(index, prep)
    tasks = [(prep/'geo'/(key+'.npz'), pins[key], ids[:, i], actions[i], valid[i])
             for i, key in enumerate(DEV)]
    arrays = dict(ids=ids, actions=actions)
    counts = []
    with (out/'fits.npz').open('xb') as stream, ProcessPoolExecutor(WORKERS) as pool:
        with zipfile.ZipFile(stream, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
            for i, (row, raw) in enumerate(pool.map(history, tasks)):
                for k, v in row.items():
                    if i == 0:
                        arrays[k] = np.empty((len(METHODS), len(DEV), *v.shape[1:]), dtype=v.dtype)
                    arrays[k][:, i] = v
                counts.append(len(raw['ids']))
                for k, value in raw.items():
                    with archive.open(f'{i:03d}_{k}.npy', 'w') as dst:
                        np.lib.format.write_array(dst, value, allow_pickle=False)
                if i % 10 == 9:
                    print(i+1, 'histories', sum(counts), 'unique addresses', flush=True)
    validate(arrays)
    with (out/'private.npz').open('xb') as f:
        np.savez_compressed(f, **arrays)
    summary = dump(out/'summary.json', summarize(arrays, counts))
    dump(out/'done.json', dict(stage='motion', parents=PARENTS, methods=list(METHODS),
                               script=digest(__file__), private=digest(out/'private.npz'),
                               fits=digest(out/'fits.npz'), summary=summary))


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))

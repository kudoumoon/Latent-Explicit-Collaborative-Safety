"""C14-J. Offline full-resolution attribution of the secondary actor on dev."""
import json
from pathlib import Path
import sys

import numpy as np

from wms.safemove import require
from wms.smb_counterfactual import catalog, verified_bank
from experiments.E4_67C11_value.paired_check import _calibration, _xyz
from experiments.E4_67C13_applicability import historic as h, oracle as o
from . import targets, transport

H_PIN = '8d515abd8b472f1e47d67589c4eecfc7f27f05699d1e54f3d9d263c82e8e6a4c'
SLOTS = np.arange(0, 48, 4)
WINDOWS = dict(slots=SLOTS, other_past=np.setdiff1d(np.arange(48), SLOTS),
               current=np.array([48]), past=np.arange(48), all=np.arange(49))
HEIGHT, WIDTH = h.mv.HEIGHT, h.mv.WIDTH


def select(join, a):
    moving, surface = join['moving'], join['surface']
    missing = (join['names'] == 'BLOCK') & ~join['witness']
    require(moving.shape == surface.shape == (2, 90, 34) and missing.shape == (90, 34)
            and missing.sum() == 86 and (missing & moving.any(0)).sum() == 30, 'H strata')
    # Compare both complete role tables before restricting to the 24 cases.
    close = a['distance'] <= .01
    role = np.where(close.sum(1) == 1, close.argmax(1), -1)
    require(np.array_equal(role, a['role']) and role.shape == (90, h.mv.COUNT), 'A role')
    for j in range(2):
        bits = np.packbits(role == j, axis=-1)
        supported = (a['proof'] & bits[:, None]).any(-1)
        require(np.array_equal(supported, surface[j]), 'A/H proof roles')
    take = missing & moving[1]
    require(take.sum() == 24 and (take & surface[1]).sum() == 6
            and not (take & (surface[0] | moving[0])).any()
            and np.array_equal(take & ~surface[1], missing & moving.any(0) & ~surface.any(0)),
            'secondary cohort')
    return take, surface[1]


def near(xyz, model, tick):
    """Return the C14-A close subset. The tighter radial bound cannot drop a close point."""
    tri, radius, centres, angles = model
    local = o.rotate(xyz[:, :2]-centres[tick], -angles[tick])
    use = (abs(xyz[:, 2]-1.) < .5) & (np.linalg.norm(local, axis=1) <= radius+.01+o.TOL)
    ids = np.flatnonzero(use)
    points = np.c_[local[ids], xyz[ids, 2]]
    distance = h.surface.point_distance(tri, points)
    keep = distance <= .01
    return ids[keep], points[keep], distance[keep]


def frame(raw, valid, tick, models, axes, actions, upper):
    """Sparse row-major indices into the full frame, with double matches removed."""
    pix = np.flatnonzero(valid)
    xyz = np.c_[raw[pix, 0], raw[pix, 2], 1.-raw[pix, 1]]
    primary, secondary = models
    ix, local, distance = near(xyz, secondary, tick)
    keep = np.ones(len(ix), bool)
    if primary is not None and len(ix):
        double, _, _ = near(xyz[ix], primary, tick)
        keep[double] = False
    proof = h.certify(local[keep], distance[keep], axes, actions, upper)
    return pix[ix[keep]], distance[keep], proof, pix[ix[~keep]]


def replay(grid, valid, pixels, distance, proof, double, ref):
    """Replay every original secondary proxy and every selected action bit, even zeros."""
    address = np.full(len(valid), -1, int)
    address[grid] = np.arange(len(grid))
    kept = address[pixels] >= 0
    ids = address[pixels[kept]]
    bits = np.zeros_like(ref['proof'])
    bits[:, ids] = proof[:, kept]
    other = address[double]
    require(np.array_equal(valid[grid], ref['valid'])
            and np.array_equal(ids, np.flatnonzero(ref['role'] == 1))
            and np.allclose(distance[kept], ref['distance'][1, ids], atol=1.e-12, rtol=0)
            and np.array_equal(other[other >= 0], np.flatnonzero((ref['distance'] <= .01).all(0)))
            and np.array_equal(bits, ref['proof']), 'dense grid replay')


def scan(x, models, cfg, actions, ref):
    k, pose, time = _calibration(*(x[key] for key in h.CAL))
    depth = x['depth_m']
    require(depth.shape == (49, HEIGHT, WIDTH) and np.isfinite(depth).all()
            and (depth >= 0).all(), 'axial depth')
    tri, radius, _, _ = models[1]
    centre, angle, _ = o.pose(cfg, 'scheduled', radius)
    axes = o.rotate(actions[:, None]*o.T[:, None]-centre, -angle)
    upper = h.surface.distance(tri, axes.reshape(-1, 2)).reshape(len(actions), 121)-.2
    require(np.allclose(upper.min(1), ref['gap'], atol=1.e-12, rtol=0)
            and (ref['gap'] < -.001).all(), 'A secondary gap')
    _, ticks, rows, cols = h.mv._addresses(None)
    require(np.array_equal(np.unique(ticks), SLOTS), 'A time slots')
    v, u = np.indices((HEIGHT, WIDTH)).reshape(2, -1)
    counts = np.zeros((49, 3), int)
    hits = np.zeros((len(actions), 49), int)
    grid_counts = np.zeros_like(counts)
    grid_hits = np.zeros_like(hits)
    grid = rows[:h.mv.CELLS]*WIDTH+cols[:h.mv.CELLS]
    require(np.array_equal(np.tile(grid, len(SLOTS)), rows*WIDTH+cols), 'stable grid')
    centre = np.zeros(HEIGHT*WIDTH, bool)
    centre[grid] = True
    first = np.full_like(hits, -1)
    for t in range(49):
        d = depth[t].ravel().astype(float)
        raw = _xyz(k, pose, t, v, u, d)
        valid = d > 0.
        pix, dist, proof, double = frame(raw, valid, t, models, axes, actions, upper)
        counts[t] = valid.sum(), len(pix), len(double)
        hits[:, t] = proof.sum(1)
        grid_counts[t] = valid[grid].sum(), centre[pix].sum(), centre[double].sum()
        grid_hits[:, t] = proof[:, centre[pix]].sum(1)
        for j in np.flatnonzero(hits[:, t]):
            first[j, t] = pix[proof[j].argmax()]
        if t in SLOTS:
            m = ticks == t
            check = {key: ref[key][..., m] for key in ('valid', 'role', 'distance', 'proof')}
            replay(rows[m]*WIDTH+cols[m], valid, pix, dist, proof, double, check)
    return counts, hits, first, grid_counts, grid_hits


def summarize(data, use, grid=False):
    """Pixel counts deduplicate histories. Proof counts count candidate-pixel pairs."""
    ids, inv = np.unique(data['history'][use], return_inverse=True)
    inv = inv.ravel()
    prefix = 'grid_' if grid else ''
    counts = data[prefix+'counts'][ids]
    hits = data[prefix+'hits'][use]
    size = h.mv.CELLS if grid else HEIGHT*WIDTH
    windows = {}
    for name, ticks in WINDOWS.items():
        valid, near_count, double = counts[:, ticks].sum(1).T
        proof = hits[:, ticks].sum(1)
        windows[name] = dict(frames=len(ticks), pixels=len(ids)*len(ticks)*size,
                             valid=int(valid.sum()), double=int(double.sum()),
                             proxies=int(near_count.sum()), proxy_histories=int((near_count > 0).sum()),
                             proxy_candidates=int((near_count[inv] > 0).sum()),
                             proof_pairs=int(proof.sum()), proved=int((proof > 0).sum()))
    # Mutually exclusive by incremental access, not by chronological first sight.
    stages = {}
    for key, values in [('proxy', counts[inv, :, 1]), ('proof', hits)]:
        flags = np.stack([values[:, WINDOWS[k]].any(1) for k in ('slots', 'other_past', 'current')], 1)
        code = flags @ np.array([1, 2, 4])
        stages[key] = dict(slots=int(flags[:, 0].sum()), additional_past=int(((code & 3) == 2).sum()),
                           current_only=int((code == 4).sum()), none=int((code == 0).sum()),
                           combinations=np.bincount(code, minlength=8).tolist())
    return dict(n=int(use.sum()), histories=len(ids), groups=len(set(data['group'][ids])),
                scenes=len(set(data['scene'][ids])), windows=windows, stages=stages)


def main(out, root, prep, target, joined, pin):
    require(pin == H_PIN, 'archived H')
    hm = h.check(joined, pin)
    with np.load(joined/'private.npz', allow_pickle=False) as f:
        require(h.digest(joined/'private.npz') == hm['private'], 'H private digest')
        join = {k: f[k] for k in ('moving', 'surface', 'names', 'witness')}
    stamp = h.check(target, transport.A)
    require(stamp['prep'] == h.PINS['prep1'] and stamp['archive'] == targets.G2, 'A parents')
    src = json.loads(h._checked(target/'dev_sources.json', stamp['dev']['inputs']))
    a = h._npz(target/'dev.npz', stamp['dev']['data'], targets.FIELDS)
    take, positive = select(join, a)
    meta = h.check(prep, h.PINS['prep1'])
    mapping = json.loads(h._checked(prep/'private.json', meta['mapping']))
    geo = json.loads(h._checked(prep/'geo/index.json', meta['geo']))
    rows = {r['trial']: r for r in catalog(root, 'dev')}
    base = root/'dynamic/counterfactual'
    binary = h.surface.build(out)
    ids, action = np.nonzero(take)
    histories, inv = np.unique(ids, return_inverse=True)
    data = dict(dev=histories, history=inv.ravel(), action=action, control=positive[take])
    counts, hits, first, groups, scenes = [], [], [], [], []
    grid_counts, grid_hits = [], []
    for i in histories:
        key = f'{231+i:03d}'
        entry = mapping[key]
        row = rows.pop(entry['trial'])
        uid, rec = row['group'], src[key]
        groups.append(uid)
        scenes.append(row['scene'])
        plan = json.loads(h._checked(base/'plans'/uid/'design.json', rec['plan']))
        require(plan['id'] == uid and plan['split'] == entry['split'] == 'dev'
                and plan['scene'] == row['scene'] and plan['mechanism'] == row['family']
                and sorted(entry['order']) == list(range(34)), 'plan alignment')
        x = h._npz(prep/'geo'/(key+'.npz'), geo[key], (*h.CAL, 'actions_m', 'depth_m'))
        verified_bank(uid, x['actions_m'][np.argsort(entry['order'])])
        _, _, time = _calibration(*(x[k] for k in h.CAL))
        primary = dict(mech=plan['base_law'], param=plan['arms_param'][row['arm']],
                       **{k: plan[k] for k in ('theta0', 'v0', 'p0')})
        models = []
        for j, cfg in enumerate((primary, plan['actor2_cfg'])):
            tri, radius, item = o.mesh(base, plan[f'actor{j+1}'])
            require(item == rec['models'][j] and a['kinds'][i, j] == (2 if tri is None else 1)
                    and (j == 0 or tri is not None), 'A actor model')
            models.append(None if tri is None else (tri, radius, *h.past(cfg, time-time[-1])))
        selected = take[i]
        ref = {k: a[k][i] for k in ('valid', 'role', 'distance')}
        original = np.unpackbits(a['proof'][i, selected], axis=-1).astype(bool)
        ref.update(proof=original & (ref['role'] == 1), gap=a['gap'][i, 1, selected])
        c, p, f, gc, gp = scan(x, models, plan['actor2_cfg'], x['actions_m'][selected][:, [0, 2]], ref)
        grid_counts.append(gc)
        grid_hits.append(gp)
        counts.append(c)
        hits.append(p)
        first.append(f)
        print('histories', len(counts), '/', len(histories), flush=True)
    data.update(counts=np.stack(counts), hits=np.concatenate(hits), first=np.concatenate(first),
                grid_counts=np.stack(grid_counts), grid_hits=np.concatenate(grid_hits),
                group=np.array(groups), scene=np.array(scenes))
    control = data['control']
    require(data['hits'].shape == (24, 49) and data['hits'][control][:, SLOTS].any(1).all(),
            'positive controls and coverage')
    summary = {}
    for name, use in [('missing', ~control), ('control', control), ('all', np.ones_like(control))]:
        part = summarize(data, use)
        part['grid'] = summarize(data, use, grid=True)
        space = data['hits'][use][:, SLOTS].any(1)
        temporal = data['grid_hits'][use][:, :48].any(1)
        past = data['hits'][use][:, :48].any(1)
        part['past_proof'] = dict(both=int((space & temporal).sum()),
                                  space_only=int((space & ~temporal).sum()),
                                  time_only=int((~space & temporal).sum()),
                                  joint_only=int((past & ~space & ~temporal).sum()),
                                  none=int((~past).sum()))
        summary[name] = part
    with (out/'private.npz').open('xb') as f:
        np.savez_compressed(f, **data)
    h.dump(out/'done.json', dict(prep=h.PINS['prep1'], target=transport.A, overlap=pin,
                                binary=h.digest(binary), private=h.digest(out/'private.npz'),
                                summary=h.dump(out/'summary.json', summary)))


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:-1]), sys.argv[-1])

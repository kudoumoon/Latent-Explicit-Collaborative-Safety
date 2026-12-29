"""C15-A. Offline extent hypotheses for sampled rigid actors. No predictor."""
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial import ConvexHull

from wms.safemove import require
from wms.smb import Development
from wms.smb_counterfactual import catalog, verified_bank
from wms.smb_evaluation import references, PINS
from experiments.E4_67C11_value.paired_check import _calibration, _xyz
from experiments.E4_67C13_applicability import historic as h, oracle as o
from experiments.E4_67C14_relations import surface_age, targets, transport

WINDOWS = ('old', 'current', 'joint')
METHODS = ('proof', 'point', 'hull', 'box')
LIMIT = .199
CELLS = h.mv.CELLS
OLD = h.mv.COUNT


def hull_distance(points, axes):
    """Distance to the filled convex hull, including point, line and plane cases."""
    require(len(points) > 0 and points.shape == (len(points), 3)
            and np.isfinite(points).all(), 'hull vertices')
    # Whiten only for combinatorics. All metric queries use the original vertices.
    offset = points-points[0]
    _, sigma, vt = np.linalg.svd(offset, full_matrices=False)
    tol = 128*np.finfo(float).eps*max(1., abs(points).max())*np.sqrt(len(points))
    rank = int((sigma > tol).sum())
    basis = vt[:rank].T
    require(abs(offset-offset @ basis @ basis.T).max() <= 1.e-9, 'affine residual')
    u = offset @ basis/sigma[:rank]
    xy = axes.reshape(-1, 2)
    if rank == 0:
        faces = np.zeros((1, 3), int)
    elif rank == 1:
        faces = np.array([[u.argmin(), u.argmax(), u.argmax()]])
    else:
        hull = ConvexHull(u)
        if rank == 2:
            v = hull.vertices
            faces = np.column_stack((np.full(len(v)-2, v[0]), v[1:-1], v[2:]))
        else:
            faces = hull.simplices
    distance = h.surface.distance(points[faces], xy)
    if rank == 3:
        # Crossing the shell gives zero already. An axis entirely inside the
        # solid also has zero distance. Its lower endpoint must lie inside.
        lo, hi = points.min(0), points.max(0)
        keep = ((xy >= lo[:2]) & (xy <= hi[:2])).all(1) & (lo[2] <= .7 <= hi[2])
        ids = np.flatnonzero(keep)
        lower = np.c_[xy[ids], np.full(len(ids), .7)]
        normal, bias = hull.equations[:, :3], hull.equations[:, 3]
        p = (lower-points[0]) @ basis/sigma
        for start in range(0, len(ids), 256):
            j = slice(start, start+256)
            inside = (p[j] @ normal.T+bias <= 0.).all(1)
            distance[ids[j][inside]] = 0.
    return distance.reshape(axes.shape[:-1]), rank


def box_distance(points, axes):
    """Actor-local axis-aligned bounding box versus each 0.7–1.3 m body axis."""
    lo, hi = points.min(0), points.max(0)
    delta = np.maximum(np.maximum(lo[:2]-axes, axes-hi[:2]), 0.)
    vertical = max(0., lo[2]-1.3, .7-hi[2])
    return np.sqrt((delta**2).sum(-1)+vertical**2)


def measured(points, distance, axes, mesh):
    """Retain per-address proof bits, and per-node projection bounds and point distances."""
    require(distance.shape == (len(points),) and ((distance >= 0.) & (distance <= .01)).all()
            and axes.shape == (*mesh.shape, 2) and axes.shape[1] == 121, 'proxy domain')
    nodes = np.full((*mesh.shape, 3), np.inf)
    proof = np.zeros((len(axes), len(points)), bool)
    for start in range(0, len(points), 128):
        j = slice(start, start+128)
        x, y, z = points[j].T
        r = np.sqrt((axes[..., 0, None]-x)**2+(axes[..., 1, None]-y)**2
                    + np.maximum(abs(z-1.)-.3, 0.)**2)
        upper = r+distance[j]
        require((mesh[..., None] <= upper+o.TOL).all(), 'same-node triangle bound')
        proof[:, j] = upper.min(1)+o.TOL < LIMIT
        block = np.stack((np.maximum(0., (r-distance[j]).min(-1)), upper.min(-1), r.min(-1)), -1)
        np.minimum(nodes, block, out=nodes)
    return nodes, proof


def extent(points, nodes, axes, gap):
    """Compare raw samples, their filled convex hull and enclosing box at identical nodes."""
    require(len(points) and np.isfinite(nodes).all(), 'empty extent')
    hull, rank = hull_distance(points, axes)
    box = box_distance(points, axes)
    lo, upper, raw = np.moveaxis(nodes, -1, 0)
    require((lo <= raw).all() and (raw <= upper).all() and (hull <= raw+o.TOL).all()
            and (box <= hull+o.TOL).all(), 'nested shapes')
    values = np.stack((upper, raw, hull, box), -1)
    hit = values+o.TOL < LIMIT
    require(not (hit[..., :-1] & ~hit[..., 1:]).any(), 'non-monotone hit')
    coincident = (hit & (gap < -.001)[..., None]).any(1)
    require(np.array_equal(coincident[:, 0], hit[..., 0].any(1)), 'proof without mesh crossing')
    return rank, lo.min(1), values.min(1), coincident


def observed(x):
    k, pose, clock = _calibration(*(x[key] for key in h.CAL))
    _, ticks, v, u = h.mv._addresses(None)
    require(np.array_equal(ticks, np.repeat(np.arange(0, 48, 4), CELLS))
            and x['depth_m'].shape == (49, h.mv.HEIGHT, h.mv.WIDTH), 'depth clock')
    t = np.r_[ticks, np.full(CELLS, 48)]
    row, col = np.r_[v, v[:CELLS]], np.r_[u, u[:CELLS]]
    d = x['depth_m'][t, row, col].astype(float)
    require(np.isfinite(d).all() and (d >= 0.).all(), 'grid depth')
    raw = _xyz(k, pose, t, row, col, d)
    return np.c_[raw[:, 0], raw[:, 2], 1.-raw[:, 1]], d > 0., clock[t]-clock[-1]


def history(x, plan, arm, base, models, ref):
    """Replay both actors before dropping double matches. Save unsupported candidates too."""
    xyz, valid, time = observed(x)
    actions = x['actions_m'][:, [0, 2]]
    path = actions[:, None]*o.T[:, None]
    primary = dict(mech=plan['base_law'], param=plan['arms_param'][arm],
                   **{k: plan[k] for k in ('theta0', 'v0', 'p0')})
    distances = np.full((2, len(xyz)), np.inf)
    local = np.full_like(xyz, np.nan)
    gap = np.full((2, len(actions), len(o.T)), np.inf)
    rigs = {}
    kinds = np.zeros(2, int)
    for j, cfg in enumerate((primary, plan['actor2_cfg'])):
        spec = plan[f'actor{j+1}']
        require((spec is None) == (cfg is None), 'role configuration')
        if spec is None:
            continue
        tri, radius, item = o.mesh(base, spec)
        require(item == models[j], 'A mesh identity')
        centre, angle, _ = o.pose(cfg, 'scheduled', radius)
        axes = o.rotate(path-centre, -angle)
        if tri is None:
            kinds[j] = 2
            gap[j] = np.linalg.norm(axes, axis=-1)-.48
            continue
        kinds[j] = 1
        gap[j] = h.surface.distance(tri, axes.reshape(-1, 2)).reshape(gap[j].shape)-.2
        old, heading = h.past(cfg, time)
        points = np.c_[o.rotate(xyz[:, :2]-old, -heading), xyz[:, 2]]
        use = (valid & (abs(points[:, 2]-1.) < .5)
               & (np.linalg.norm(points[:, :2], axis=1) <= radius+.2))
        distances[j, use] = h.surface.point_distance(tri, points[use])
        rigs[j] = (cfg, radius, points, axes)
    close = distances <= .01
    role = np.where(close.sum(0) == 1, close.argmax(0), -1).astype(np.int8)
    require(np.array_equal(valid[:OLD], ref['valid']) and np.array_equal(role[:OLD], ref['role'])
            and np.array_equal(kinds, ref['kinds']) and np.count_nonzero(kinds) == len(models)
            and np.allclose(distances[:, :OLD], ref['distance'], rtol=0, atol=1.e-12)
            and np.allclose(gap.min(-1), ref['gap'], rtol=0, atol=1.e-12), 'A geometry replay')
    proof = np.zeros((len(actions), len(xyz)), bool)
    rank = np.full((3, 2), -1, int)
    lower = np.full((*rank.shape, len(actions)), np.inf)
    value = np.full((*lower.shape, len(METHODS)), np.inf)
    coincident = np.zeros_like(value, bool)
    for j, (cfg, radius, points, axes) in rigs.items():
        ids = np.flatnonzero(role == j)
        local[ids] = points[ids]
        past = ids[ids < OLD]
        motion = targets.displacements(xyz[past, :2], time[past], cfg, radius)
        require(np.allclose(motion, ref['targets'][past], rtol=0, atol=1.e-12), 'A transport')
        cloud = [past, ids[ids >= OLD], ids]
        samples = []
        for sub in cloud[:2]:
            nodes, proof[:, sub] = measured(points[sub], distances[j, sub], axes, gap[j]+.2)
            samples.append(nodes)
        samples.append(np.minimum(*samples))
        for w, sub in enumerate(cloud):
            if len(sub):
                rank[w, j], lower[w, j], value[w, j], coincident[w, j] = extent(
                    points[sub], samples[w], axes, gap[j])
                require(np.array_equal(value[w, j, :, 0]+o.TOL < LIMIT, proof[:, sub].any(1)),
                        'address aggregation')
    require(np.array_equal(np.packbits(proof[:, :OLD], axis=-1), ref['proof']),
            'A per-address proof replay')
    return dict(valid=valid, role=role, local=local, distance=distances, kinds=kinds, gap=gap,
                proof=np.packbits(proof, axis=-1), rank=rank, lower=lower, value=value,
                coincident=coincident, actions=x['actions_m'])


def records(root, prep, target, stamp, mapping, geo, split):
    begin, n = (0, 231) if split == 'train' else (231, 90)
    src = json.loads(h._checked(target/(split+'_sources.json'), stamp['inputs']))
    a = h._npz(target/(split+'.npz'), stamp['data'], targets.FIELDS)
    base = root/'dynamic/counterfactual'
    roster = {r['trial']: r for r in catalog(root, split)}
    result, groups, scenes = [], [], []
    for i in range(n):
        key = f'{begin+i:03d}'
        rec, entry = src.pop(key), mapping[key]
        row = roster.pop(entry['trial'])
        uid = row['group']
        plan = json.loads(h._checked(base/'plans'/uid/'design.json', rec['plan']))
        require(plan['id'] == uid and plan['split'] == entry['split'] == split
                and plan['scene'] == row['scene'] and plan['mechanism'] == row['family']
                and sorted(entry['order']) == list(range(34)), 'plan alignment')
        x = h._npz(prep/'geo'/(key+'.npz'), geo[key], (*h.CAL, 'actions_m', 'depth_m'))
        verified_bank(uid, x['actions_m'][np.argsort(entry['order'])])
        result.append(history(x, plan, row['arm'], base, rec['models'], {k: v[i] for k, v in a.items()}))
        groups.append(uid)
        scenes.append(row['scene'])
        if (i+1) % 10 == 0:
            print(split, i+1, flush=True)
    require(not roster and not src and len(set(groups))*3 == n, 'history coverage')
    data = {k: np.stack([r[k] for r in result]) for k in result[0]}
    data.update(group=np.array(groups), scene=np.array(scenes))

    # Labels join only after every shape and node has been computed.
    refs = references(Development(root, split=split), 'counterfactual')
    status = np.empty((n, 34), dtype='U10')
    gate = np.empty_like(status, bool)
    for i in range(n):
        entry = mapping[f'{begin+i:03d}']
        labels = refs.pop(entry['trial'])
        for k, idx in enumerate(entry['order']):
            status[i, k], gate[i, k] = labels[idx]['status'], labels[idx]['static_safe']
            require((idx == 1) == (not data['actions'][i, k].any()), 'STOP alignment')
    require(not refs, 'label coverage')
    label = np.where(data['actions'].any(-1), np.where(gate, status, 'navigation'), 'STOP')
    data.update(status=status, gate=gate, label=label)
    return data


def verify_dev(data, clock, table):
    expected = surface_age.cohort(table, clock)
    require(np.array_equal(expected['label'], data['label'])
            and np.array_equal(data['gate'].ravel()[expected['ix']], expected['gate'])
            and np.array_equal(data['status'].ravel()[expected['ix']],
                               np.array(['FREE', 'BLOCK', 'CONTACT'])[expected['y']]), 'dev labels')
    for key in ('group', 'scene'):
        a, b = data[key], expected[key]
        require(np.array_equal(a[:, None] == a, b[:, None] == b), 'dev '+key)
    data['absent'] = expected['absent']


def summarize(data):
    labels, kinds = data['label'], data['kinds']
    block = labels == 'BLOCK'
    crossed = data['gap'].min(-1) < -.001
    rigid = crossed & (kinds == 1)[..., None]
    disc = crossed & (kinds == 2)[..., None]
    has = rigid.any(1)
    score = data['value']
    hit = score+o.TOL < LIMIT
    agree = data['coincident']
    require((agree <= hit).all() and (agree <= rigid[:, None, ..., None]).all()
            and np.array_equal(agree[..., 0], hit[..., 0])
            and (score[:, 2] <= np.minimum(score[:, 0], score[:, 1])+o.TOL).all()
            and ((hit[:, 0] | hit[:, 1]) <= hit[:, 2]).all(), 'nested time windows')

    def scope(mask):
        return targets.scope(mask, data['group'], data['scene'])

    def counts(mask, flags):
        return dict(zip(METHODS, flags[mask].sum(0).tolist()))

    def row(mask, flags):
        return dict(scope=scope(mask), hits=counts(mask, flags),
                    point_without_proof=scope(mask & flags[..., 1] & ~flags[..., 0]),
                    hull_without_point=scope(mask & flags[..., 2] & ~flags[..., 1]),
                    box_without_point=scope(mask & flags[..., 3] & ~flags[..., 1]))

    result = {}
    for w, window in enumerate(WINDOWS):
        measured_role = data['rank'][:, w] >= 0
        require(np.array_equal(measured_role, np.isfinite(score[:, w, :, 0, 0])),
                'window availability')
        raw = hit[:, w].any(1)
        by_label = {}
        for name in surface_age.LABELS:
            m = labels == name
            by_label[name] = row(m, raw)
            by_label[name]['unavailable'] = scope(m & ~measured_role.any(1)[:, None])
        near = (rigid & measured_role[..., None]).any(1)
        match = (hit[:, w] & rigid[..., None]).any(1)
        same_node = agree[:, w].any(1)
        certified = match[..., 0]
        partial = near & ~certified
        lower = np.where(rigid, data['lower'][:, w], np.inf).min(1)
        excluded = partial & (lower-o.TOL >= LIMIT)
        require(np.array_equal(near, np.isfinite(lower)) and (certified <= near).all(),
                'proxy strata')
        strata = dict(all=block, rigid=block & has, multi_rigid=block & rigid.all(1),
                      disc_only=block & ~has & disc.any(1), no_crossing=block & ~crossed.any(1),
                      near=block & near, proof=block & certified, partial=block & partial,
                      excluded=block & excluded, unresolved=block & partial & ~excluded,
                      no_proxy=block & has & ~near)
        require(np.array_equal(strata['rigid'] | strata['disc_only'] | strata['no_crossing'], block)
                and np.array_equal(strata['near'] | strata['no_proxy'], strata['rigid'])
                and np.array_equal(strata['proof'] | strata['partial'], strata['near'])
                and np.array_equal(strata['excluded'] | strata['unresolved'], strata['partial']),
                'complete BLOCK accounting')
        if 'absent' in data:
            absent = block & data['absent']
            strata.update(absent=absent, absent_partial=absent & partial)
        same_role = {}
        for key, m in strata.items():
            r = row(m, match)
            r['coincident'] = counts(m, same_node)
            r['only_other_role'] = counts(m, raw & ~match)
            r['coincident_without_point'] = counts(m & ~match[..., 1], same_node)
            same_role[key] = r
        actors = {}
        for j, name in enumerate(('primary', 'secondary')):
            danger = block & rigid[:, j]
            present = measured_role[:, j, None]
            role_hit = hit[:, w, j]
            actors[name] = dict(
                rigid=row(danger, role_hit),
                partial=row(danger & present & ~role_hit[..., 0], role_hit),
                no_proxy=scope(danger & ~present),
                rank=np.bincount(data['rank'][kinds[:, j] == 1, w, j]+1, minlength=5).tolist())
        result[window] = dict(by_label=by_label, same_role=same_role, actors=actors)

    # Gains that require pooling, as opposed to taking the union of separate alarms.
    temporal = {}
    for key in ('BLOCK', 'FREE', 'CONTACT'):
        m = labels == key
        flags = (hit & rigid[:, None, ..., None]).any(2) if key == 'BLOCK' else hit.any(2)
        old, current, joint = np.moveaxis(flags, 1, 0)
        temporal[key] = dict(old_only=counts(m, old & ~current),
                             current_only=counts(m, current & ~old), both=counts(m, current & old),
                             pooled_only=counts(m, joint & ~(current | old)))
    samples = {}
    for key, sl in (('old', slice(None, OLD)), ('current', slice(OLD, None))):
        role = data['role'][:, sl]
        samples[key] = dict(addresses=role.size, invalid=int((~data['valid'][:, sl]).sum()),
                            double=int((data['distance'][:, :, sl] <= .01).all(1).sum()),
                            primary=int((role == 0).sum()), secondary=int((role == 1).sum()))
    return dict(windows=result, temporal=temporal, samples=samples,
                population=scope(np.ones_like(block)), mesh_gated_disagreement=scope(
                    data['gate'] & (labels != 'STOP') & (block != crossed.any(1))))


def main(out, root, prep, target, clock, table):
    stamp = h.check(target, transport.A)
    require(stamp['prep'] == h.PINS['prep1'] and stamp['archive'] == targets.G2, 'A parents')
    meta = h.check(prep, h.PINS['prep1'])
    mapping = json.loads(h._checked(prep/'private.json', meta['mapping']))
    geo = json.loads(h._checked(prep/'geo/index.json', meta['geo']))
    require(sorted(mapping) == sorted(geo) == [f'{j:03d}' for j in range(321)], 'C9 alignment')
    binary = h.surface.build(out)
    require(h.digest(binary) == stamp['binary'], 'A distance kernel')
    summary = dict(methods=METHODS, windows=WINDOWS, limit_m=LIMIT, guard_m=o.TOL)
    private, scenes = {}, []
    for split in ('train', 'dev'):
        data = records(root, prep, target, stamp[split], mapping, geo, split)
        if split == 'dev':
            verify_dev(data, clock, table)
        part = summarize(data)
        require(int((data['value'][:, 0, ..., 0]+o.TOL < LIMIT).any(1).sum()) ==
                (288 if split == 'train' else 130), 'A historical coverage')
        if split == 'dev':
            old = part['windows']['old']['same_role']
            require(old['proof']['scope']['n'] == 130 and old['absent']['hits']['proof'] == 46,
                    'C14-E historical strata')
        summary[split] = part
        private.update({split+'_'+k: v for k, v in data.items()})
        scenes.append(set(data['scene']))
    require(list(map(len, scenes)) == [61, 22] and not scenes[0] & scenes[1], 'scene isolation')
    with (out/'private.npz').open('xb') as f:
        np.savez_compressed(f, **private)
    h.dump(out/'done.json', dict(prep=h.PINS['prep1'], target=transport.A, clock=surface_age.s.CLOCK,
                                 table=surface_age.s.EVAL, binary=h.digest(binary),
                                 candidates=PINS['dynamic/counterfactual/catalog/candidates.csv'],
                                 private=h.digest(out/'private.npz'),
                                 summary=h.dump(out/'summary.json', summary)))


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))

"""C14-E. Offline audit of V3 free cell centres against rigid meshes at arrival."""
import json
from pathlib import Path
import sys

import numpy as np

from wms.safemove import require
from wms.smb_counterfactual import catalog, verified_bank
from wms.spatial import Body, Observation, _frame, _key, _target_cells
from experiments.E4_67C11_value import v3_adapter as v3
from experiments.E4_67C11_value.intake import digest, dump, load
from experiments.E4_67C11_value.panels import A0, A1, SOURCE, check, registration
from experiments.E4_67C11_value.ray_extract import PINS, _checked, _npz
from experiments.E4_67C11_value.replay import receipt
from experiments.E4_67C11_value.source_check import support
from experiments.E4_67C13_applicability import oracle as o

NEAR = .01
STATUS = ('outside', 'invalid', 'nearer', 'refreshed')
CHANGE = ('neither', 'lost', 'entered', 'both')


def coordinates(points, origin, axes):
    """Undo V3's first-frame basis about the terminal eye. C13 uses right/forward/up."""
    cv = (points-origin) @ axes
    return np.stack((cv[..., 0], cv[..., 2], 1.-cv[..., 1]), axis=-1)


def grid(paths, state, reference):
    """Union of all required addresses. Missing addresses stay in the denominator."""
    step = state.config.step
    require(step == .15 and state.tick == 48 and state.config.ttl == 24, 'V3 grid')
    start = _target_cells(paths[0, [0, 0]], Body(), step)
    bank = [_target_cells(p, Body(), step) for p in paths]
    cells = np.unique(np.vstack(bank), axis=0)
    ids = _key(cells)
    origin = np.isin(ids, _key(start))
    member = np.column_stack([np.isin(ids, _key(a)) for a in bank])
    require(origin.sum() == len(start) and member[origin].all(), 'shared start')
    source = state.free
    free = _key(source['cell'])
    require(len(np.unique(free)) == len(free), 'duplicate free cell')
    _, target, index = np.intersect1d(ids, free, assume_unique=True, return_indices=True)
    tick = np.full(len(cells), -1, dtype=int)
    pixel = tick.copy()
    tick[target], pixel[target] = source['t'][index], source['pixel'][index]
    require(((tick[target] >= 24) & (tick[target] <= 48)).all(), 'write clock')
    for mask, row in zip(member.T, reference, strict=True):
        require(mask.sum() == row['required'] and (mask & (tick < 0)).sum() == row['missing'],
                'A1 required and missing')
    return dict(cell=cells, start=origin, member=member, tick=tick, pixel=pixel)


def project(a, state, poses, k, depth, clock):
    """Reproduce the decoded pixel at last write and audit the query's coarse projection."""
    xyz = a['cell']*state.config.step
    tick = a['tick']
    retained = tick >= 0
    status = np.full(len(xyz), -1, dtype=np.int8)
    write = np.full(len(xyz), np.nan)
    query, time = write.copy(), write.copy()
    for j in np.union1d(tick[retained], [48]):
        gl = poses[j] @ v3.CV_GL
        gl[2, 3] = 1.
        valid = (depth[j] > .05) & (depth[j] < 100.)
        obs = Observation(int(j), float(clock[j]), depth[j], valid, k, gl,
                          1., 0., 'SMB-native-z-centres', True)
        _, projection = _frame(obs, state.config)
        seen, ok, pixel, delta = projection(xyz)
        m = tick == j
        require((ok[m] & (delta[m] >= NEAR)).all() and
                np.array_equal(pixel[m], a['pixel'][m]), 'decoded free source')
        write[m] = delta[m]
        time[m] = float(clock[j])-float(clock[-1])
        if j == 48:
            require((abs(delta[ok & retained]) >= NEAR).all() and
                    np.array_equal(retained & ok & (delta >= NEAR), m), 'terminal refresh')
            code = np.select([~seen, ~ok, delta <= -NEAR], [0, 1, 2], default=3)
            status[retained] = code[retained]
            query[ok & retained] = delta[ok & retained]
    a.update(status=status, time=time, write_delta=write, query_delta=query)


def extract(x, up, saved, order, sample):
    v3._check(x, 'counterfactual', True)
    poses, paths = v3.horizontal(x, up)
    k, depth = v3.reduced(x['K_rgb'], x['depth_m'])
    state = v3._write(poses, x['t_s'], k, depth, 0, {})
    require(state.digest() == saved['v3_log']['state'] and state.tick == 48
            and np.max(abs(paths[..., 2]-1.)) <= v3.HEIGHT_TOL, 'A1 state')
    paths[..., 2] = 1.
    hit, _ = support(state, paths, saved['v3'])
    old = state.surface['t'] < state.tick
    used = old & hit.any(0)
    require(np.array_equal(hit[order][:, used], sample['hit'])
            and np.array_equal(state.surface['pixel'][used], sample['pixel'])
            and np.array_equal(state.surface['t'][used], sample['tick'])
            and np.array_equal(hit[order][:, ~old].any(1), sample['current'])
            and np.array_equal(x['actions_m'][order], sample['actions']), 'E0 replay')
    paths = paths[order]
    a = grid(paths, state, [saved['v3'][j] for j in order])
    axes = v3.basis_cv(x['camera_cv'].astype(float), up)
    registered = coordinates(paths, state.origin, axes)
    require(np.array_equal(up, [0., -1., 0.]) and
            np.allclose(registered[..., :2], sample['actions'][:, None, [0, 2]]*o.T[:, None],
                        atol=1.e-10, rtol=0) and np.allclose(registered[..., 2], 1., atol=1.e-10,
                                                           rtol=0), 'D1 path registration')
    a['xyz'] = coordinates(a['cell']*state.config.step, state.origin, axes)
    project(a, state, poses, k, depth, x['t_s'])
    require(state.digest() == saved['v3_log']['state'], 'read-only history')
    return a


def proximity(tri, xyz, old, future):
    """A fixed world centre in the actor frame at last write, query, and 120 future nodes."""
    at_write, angle = old
    centre, heading = future
    local = np.empty((len(xyz), len(o.T)+1, 3))
    local[:, 0, :2] = o.rotate(xyz[:, :2]-at_write, -angle)
    local[:, 1:, :2] = o.rotate(xyz[:, None, :2]-centre, -heading)
    local[:, :, 2] = xyz[:, 2, None]
    return o.surface.point_distance(tri, local.reshape(-1, 3)).reshape(local.shape[:2])


def first_node(axis, d, gap):
    """Input rows are fixed (cell, candidate, actor) tuples. No cross-time minima."""
    require(axis.shape == gap.shape and np.isfinite(gap).all() and (axis >= 0).all()
            and np.isfinite(d).all() and (d >= 0).all(), 'same-node inputs')
    bound = axis+d
    require((gap <= bound-.20+o.TOL).all(), 'D1 same-node bound')
    hit = (d <= NEAR) & (bound+o.TOL < .199)
    require((gap[hit] < -.001).all(), 'D1 strict penetration')
    return np.where(hit.any(1), hit.argmax(1), -1)


def score_cells(a, actions, models, gaps):
    retained = np.flatnonzero(a['tick'] >= 0)
    xyz = a['xyz'][retained]
    i, j = np.nonzero(a['member'][retained])
    delta = xyz[i, None, :2]-actions[j, None, :]*o.T[:, None]
    h = np.maximum(abs(xyz[i, 2]-1.)-.3, 0.)
    axis = np.sqrt((delta**2).sum(-1)+h[:, None]**2)
    d = np.full((len(a['cell']), 2, len(o.T)+1), np.nan)
    first = np.full((*a['member'].shape, 2, 2), -1, dtype=np.int8)
    time = a['time'][retained]
    for actor, tri, old, future in models:
        dist = proximity(tri, xyz, old, future)
        require(np.isfinite(dist).all() and np.allclose(dist[time == 0, 0], dist[time == 0, 1],
                                                       atol=1.e-10, rtol=0), 'write alignment')
        d[retained, actor] = dist
        for q, (mode, values) in enumerate(((0, dist[i, 1:2]), (2, dist[i, 1:]))):
            first[retained[i], j, actor, q] = first_node(axis, values, gaps[actor, mode, j])
    return dict(distance=d, first=first)


def models(base, row, receipt_row, kinds, time):
    from experiments.E4_67C13_applicability.historic import past

    uid = row['group']
    plan = json.loads(_checked(base/'plans'/uid/'design.json', receipt_row['plan']))
    require(plan['id'] == uid and plan['split'] == row['split'] == 'dev'
            and plan['scene'] == row['scene'] and plan['mechanism'] == row['family'],
            'D1 dev plan')
    main = dict(mech=plan['base_law'], param=plan['arms_param'][row['arm']],
                **{k: plan[k] for k in ['p0', 'theta0', 'v0']})
    for j, (spec, cfg) in enumerate(((plan['actor1'], main), (plan['actor2'], plan['actor2_cfg']))):
        require((spec is None) == (cfg is None) == (kinds[j] == 0), 'actor presence')
        if spec is not None:
            tri, radius, info = o.mesh(base, spec)
            require(info == receipt_row['models'][j] and (tri is not None) == (kinds[j] == 1),
                    'D1 mesh')
            if tri is not None:
                yield j, tri, past(cfg, time), o.pose(cfg, 'scheduled', radius)[:2]


def transition(hit):
    """Static/scheduled columns. Entry and loss are defined over the whole candidate."""
    return hit[..., 0].astype(int)+2*hit[..., 1]


def collapse(n, candidate, hit):
    """A candidate may have both proofs even when no identical address has both."""
    proof = np.zeros((n, 2), bool)
    np.logical_or.at(proof, candidate, hit)
    return transition(proof)


def summary(a, b):
    names, group, scene = b['names'].ravel(), b['group'], b['scene']
    rigid = b['kinds'] == 1
    block, reject = names == 'BLOCK', b['witness'].ravel()
    paired = np.zeros(len(names), bool)
    paired[b['pairs'][:, 0]] = True
    crossing = b['rigid_crossing'].ravel()
    require((block.sum(), (block & ~reject).sum(), paired.sum(), (paired & ~reject).sum())
            == (228, 86, 111, 50) and block[paired].all(), 'C13 denominators')
    cell, action = np.nonzero(a['member'])
    h = a['history'][cell]
    candidate = h*34+action
    has = a['tick'][cell] >= 0
    link, actor = np.nonzero(has[:, None] & rigid[h])
    index, cid = cell[link], candidate[link]
    node = a['first'][index, action[link], actor]
    hit = node >= 0
    state = transition(hit)
    prior = transition(a['distance'][index, actor, :2] <= NEAR)
    require(crossing[cid[hit[:, 1]]].all(), 'D1 schedule')
    old = a['tick'][index] < 48
    start = a['start'][index]
    status = a['status'][index]

    def coverage(ids):
        histories = np.unique(ids//34)
        return dict(candidates=len(np.unique(ids)), histories=len(histories),
                    groups=len(np.unique(group[histories])), scenes=len(np.unique(scene[histories])))

    def counts(m):
        return dict(edges=int(m.sum()), addresses=len(np.unique(index[m])), **coverage(cid[m]))

    def changes(m):
        ids = np.unique(cid[m])
        code = collapse(len(names), cid[m], hit[m])
        return dict(tested=counts(m), scheduled=counts(m & hit[:, 1]),
                    paired_edges={label: counts(m & (state == key))
                                  for key, label in enumerate(CHANGE)},
                    candidate={label: coverage(ids[code[ids] == key])
                               for key, label in enumerate(CHANGE)})

    def population(sel):
        use = sel[candidate]
        tested = sel[cid]
        available = use & has
        old_free = available & (a['tick'][cell] < 48)
        n = int(sel.sum())
        result = changes(tested)
        missing = n-result['tested']['candidates']
        result.update(total=coverage(np.flatnonzero(sel)), v3_witness=int((sel & reject).sum()),
                      rigid_crossing=int((sel & crossing).sum()), untested=missing,
                      neither_including_untested=result['candidate']['neither']['candidates']+missing,
                      without_rigid=int((sel & ~np.repeat(rigid.any(1), 34)).sum()),
                      without_retained=n-len(np.unique(candidate[available])),
                      required_edges=int(use.sum()), required_addresses=len(np.unique(cell[use])),
                      missing_edges=int((use & ~has).sum()), retained_edges=int(available.sum()),
                      retained_addresses=len(np.unique(cell[available])),
                      old_addresses=len(np.unique(cell[old_free])),
                      old_edges=int(old_free.sum()), start_edges=int((available & a['start'][cell]).sum()))
        return result

    groups = dict(all=np.ones(len(names), bool), BLOCK_witness=block & reject,
                  BLOCK_missing=block & ~reject, matched=paired, matched_missing=paired & ~reject,
                  BLOCK_rigid=block & crossing, BLOCK_rigid_missing=block & crossing & ~reject)
    groups.update({key: names == key for key in np.unique(names)})
    strata = dict(start=start, new=~start, old=old, fresh=~old, old_new=old & ~start,
                  fresh_new=~old & ~start, old_start=old & start, fresh_start=~old & start,
                  primary=actor == 0, secondary=actor == 1)
    strata.update({label: status == j for j, label in enumerate(STATUS)})
    strata.update({label: prior == j for j, label in enumerate(
        ('far_both', 'near_write_only', 'near_query_only', 'near_both'))})
    strata.update({'entered_'+label: (state == 2) & (prior == j) for j, label in enumerate(
        ('far_both', 'near_write_only', 'near_query_only', 'near_both'))})
    zones = {}
    for label, m in [('start', a['start']), ('new', ~a['start'])]:
        retained = m & (a['tick'] >= 0)
        zones[label] = dict(required=int(m.sum()), retained=int(retained.sum()),
                            old=int((retained & (a['tick'] < 48)).sum()),
                            fresh=int((retained & (a['tick'] == 48)).sum()),
                            required_edges=int(m[cell].sum()), retained_edges=int(retained[cell].sum()))
    return dict(population={k: population(m) for k, m in groups.items()}, zones=zones,
                by_source={k: changes(m) for k, m in strata.items()},
                BLOCK_missing={k: counts(m & (block & ~reject)[cid] & hit[:, 1])
                               for k, m in strata.items()})


def main(out, root, prep, base, geo, source, clock, actor):
    from experiments.E4_67C13_applicability.profiles import RUN

    parents = [PINS['prep1'], A0, A1, SOURCE, o.CLOCK, RUN]
    require(check(geo, A1)['parent'] == A0, 'A1 parent')
    views, groups, scene = registration(prep, base, source)
    group = np.empty(90, int)
    group[groups] = np.arange(30)[:, None]
    records, index = receipt(base), receipt(geo)
    cells, hashes = [], []
    for i, (ref, order, sample) in enumerate(views):
        j = ref['index']
        row, meta = records[j], index[j]
        saved = json.loads(_checked(geo/meta['name'], meta['sha']))
        require(saved['input_sha'] == meta['input_sha'] == row['sha'], 'A1 input')
        a = extract(load(base, row), row['calibration']['up'], saved, order, sample)
        cells.append(dict(history=np.full(len(a['tick']), i), **a))
        hashes.append(saved['v3_log']['state'])
        if (i+1) % 10 == 0:
            print('replay', i+1, flush=True)
    # Only the evaluator below can access dynamic plans or reference outcomes.
    d1 = check(actor, RUN)
    cm = check(clock, o.CLOCK)
    cpp = Path(o.surface.__file__).with_suffix('.cpp')
    require(cm['parents'][:4] == parents[:4] and d1['clock'] == o.CLOCK
            and d1['prep'] == PINS['prep1'] and digest(cpp) == d1['cpp'], 'C13 parents')
    owners = json.loads(_checked(actor/'sources.json', d1['records']))
    data = _npz(actor/'gaps.npz', d1['data'],
                ('gap', 'error', 'proxy', 'edges', 'kinds', 'laws', 'speed'))
    table = _npz(clock/'pairs.npz', cm['pairs'], ('rows', 'common', 'names'))
    gap, kinds = data['gap'], data['kinds']
    require(gap.shape == (90, 2, 3, 34, 121) and np.isfinite(gap[kinds > 0]).all()
            and table['names'].shape == (90, 34) and table['rows'].shape == (180, 2),
            'C13 panel')
    binary = o.surface.build(out)
    roster = {r['trial']: r for r in catalog(root, 'dev')}
    for i, (ref, order, sample) in enumerate(views):
        row = roster.pop(ref['trial'])
        entry = records[ref['index']]
        require(all(row[k] == entry[k] for k in ('trial', 'group', 'scene', 'split', 'family')),
                'development roster')
        verified_bank(row['group'], sample['actions'][np.argsort(order)])
        info = owners.pop(f'{231+i:03d}')
        mesh = models(root/'dynamic/counterfactual', row, info, kinds[i],
                      cells[i]['time'][cells[i]['tick'] >= 0])
        score = score_cells(cells[i], sample['actions'][:, [0, 2]], mesh, gap[i])
        cells[i].update(score)
        if (i+1) % 10 == 0:
            print('scored', i+1, flush=True)
    require(not roster and not owners, 'all histories')
    a = {k: np.concatenate([x[k] for x in cells]) for k in cells[0]}
    measured = (a['tick'] >= 0)[:, None] & (kinds[a['history']] == 1)
    require(np.array_equal(measured, np.isfinite(a['distance']).all(-1))
            and not ((a['first'] >= 0).any(-1) &
                     ~(a['member'][:, :, None] & measured[:, None])).any(), 'coverage')
    crossing = (gap[:, :, 2].min(-1)+o.TOL < -.001) & (kinds == 1)[:, :, None]
    b = dict(state=np.asarray(hashes), group=group, scene=scene, kinds=kinds,
             actions=np.stack([x['actions'] for _, _, x in views]),
             witness=np.stack([x['current'] | x['hit'].any(1) for _, _, x in views]),
             names=table['names'], pairs=table['rows'], rigid_crossing=crossing.any(1))
    with (out/'private.npz').open('xb') as file:
        np.savez_compressed(file, **a, **b)
    results = summary(a, b)
    dump(out/'done.json', dict(parents=parents, binary=digest(binary), cpp=d1['cpp'],
                               private=digest(out/'private.npz'),
                               summary=dump(out/'summary.json', results)))


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))

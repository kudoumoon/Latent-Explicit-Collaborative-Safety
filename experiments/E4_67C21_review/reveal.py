"""C21 F1 control. Fixed-clock old-site audit on previously observed dev depth."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

import numpy as np

from experiments.E4_67C11_value.intake import digest, dump, fingerprint, load
from experiments.E4_67C11_value.replay import receipt
from experiments.E4_67C11_value.v3_adapter import GRIDS, horizontal
from experiments.E4_67C20_data.support import PINS, read_record
from wms.safemove import require
from wms.spatial import Body, distances

PARENTS = (*PINS[:2], '340bf2eae7e1571732bec857d68f1687f5ef2e507132c0c39165a93df65df066')
ARMS = ('reread', 'local24', 'native48', 'grid48')
OFFSETS = np.array([(du, dv) for dv in (-1, 0, 1) for du in (-1, 0, 1)])


def project(uv, z, pose, k):
    ray = np.r_[(uv - k[:2, 2]) / k.diagonal()[:2], 1.]
    return pose[:3, :3] @ (ray * z) + pose[:3, 3]


def sweep(point, path):
    p = np.asarray(point)[None]
    distance = float(distances(p, path, Body.half)[0])
    start = float(distances(p, path[[0, 0]], Body.half)[0])
    return dict(distance_m=distance, start_m=start, strict=distance < .195 and start > .205)


def probe(old, path, pose, k, d, grid=False):
    """One 9-address footprint. Missing addresses stay unfilled and unpaid reads are counted."""
    q = np.linalg.solve(pose[:3, :3], old - pose[:3, 3])
    z = float(q[2])
    r = dict(budget=9, reads=0, valid=0, expected_m=z, state='outside', strict_hits=0)
    if z <= .05:
        if z > 0:
            r['state'] = 'incomplete'
        return r
    uv = q[:2] / z * k.diagonal()[:2] + k[:2, 2]
    h, w = d.shape
    if np.any(np.rint(uv) < 0) or np.any(np.rint(uv) >= [w, h]):
        return r
    if grid:
        u, du, v, dv = GRIDS[d.shape]
        origin, step, size = np.array([u, v]), np.array([du, dv]), [80, 60]
    else:
        origin, step, size = np.zeros(2, int), np.ones(2, int), [w, h]
    center = np.rint((uv - origin) / step).astype(int)
    index = center + OFFSETS
    inside = ((index >= 0) & (index < size)).all(1)
    if not inside[4]:
        r['state'] = 'grid_uncovered' if grid else 'outside'
        return r
    pixels = origin + index * step
    depths = np.zeros(9)
    depths[inside] = d[pixels[inside, 1], pixels[inside, 0]]
    valid = inside & (depths > .05) & (depths < 100.)
    points = {int(i): project(pixels[i], depths[i], pose, k) for i in np.flatnonzero(valid)}
    r.update(reads=int(inside.sum()), valid=int(valid.sum()), state='incomplete',
             center_uv=pixels[4].tolist(), offset_px=(pixels[4] - uv).tolist(),
             depths_m=[float(t) if ok else None for t, ok in zip(depths, inside)],
             strict_hits=sum(sweep(point, path)['strict'] for point in points.values()))
    if not valid[4]:
        return r
    mismatch = float(np.linalg.norm(points[4] - old))
    hit = sweep(points[4], path)
    r.update(center_error_m=mismatch, center_sweep=hit)
    # C11 points._revisit geometry. A grid footprint has gaps between its measured rays.
    if mismatch <= .010:
        r['state'] = 'support' if hit['strict'] else 'lost_sweep'
    elif depths[4] < z - .010:
        r['state'] = 'occluded'
    elif valid.all():
        r['state'] = 'deeper' if depths.min() > z + .16 else 'ambiguous'
    return r


def update(result, tick, applicable, grid=False):
    """The 3x3 footprint is a local cue, without a bound between depth rays."""
    if tick != 48 or not applicable:
        return 'unresolved'
    if result['state'] == 'support':
        return 'confirmed'
    if result['state'] == 'deeper' and not grid:
        return 'local_conflict'
    return 'unresolved'


def check_prefix(a, x):
    require(all(np.array_equal(a[k], x[k][:25]) for k in ('depth_m', 'valid', 't_s'))
            and np.array_equal(a['K_rgb'], x['K_rgb'])
            and np.allclose(x['camera_cv'][24] @ a['camera_cv'], x['camera_cv'][:25],
                            atol=.0001, rtol=0), 'unaligned observed prefix')


def review(early, late, source):
    """Same late coordinate frame, clock and proposed polyline in every arm."""
    x, poses, path = late
    _, pre, _ = early
    t, uv = source['tick'], np.array(source['native_uv'])
    require(0 <= t <= 24 and len(poses) == 49 and len(pre) == 25, 'observed source')
    k = x['K_rgb'].astype(float)
    d = x['depth_m']
    z = float(d[t, uv[1], uv[0]])
    require(.05 < z < 100 and np.linalg.norm(project(uv, z, pre[t], k) - source['xyz']) < .0001,
            'frozen witness origin')
    old = project(uv, z, poses[t], k)
    hit = sweep(old, path)
    arms = {}
    for arm, j in zip(ARMS, (t, 24, 48, 48), strict=True):
        grid = arm == 'grid48'
        r = probe(old, path, poses[j], k, d[j], grid)
        r.update(frame=j, update=update(r, j, hit['strict'], grid))
        arms[arm] = r
    require(arms['reread'].get('center_uv') == uv.tolist(), 'source reprojection')
    # The opportunity trace cannot nominate a tick, change an arm or reassign its budget.
    trace = []
    for j in range(25, 49):
        local = probe(old, path, poses[j], k, d[j])
        coarse = probe(old, path, poses[j], k, d[j], True)
        trace.append(dict(frame=j, native=local, grid=coarse))
    require(trace[-1]['native'] == {k: v for k, v in arms['native48'].items()
                                     if k not in ('frame', 'update')}, 'terminal consistency')
    return dict(source=t, uv=uv.tolist(), source_age=48-t, expired=48-t > 24,
                old_xyz=old.tolist(), old_sweep=hit, arms=arms, trace=trace)


def read_group(group, base, geo, index):
    f, rows = group['features'], group['rows']
    require(f['identical'] and len(rows) == 5 and len(f['align']) == 2
            and all(a['aligned'] and a['same'] for a in f['align']), 'C20 F1 pairing')
    i, j = f['early']
    u, v = f['late']
    roles = {i: 'uncertainty_only', j: 'uncertainty_only', f['never']: 'never_seen_control',
             u: 'reveal', v: 'reveal'}
    require(set(roles) == set(range(5)), 'F1 roles')
    batch, cases = [], []
    for slot, (row, full) in enumerate(zip(rows, group['inputs'], strict=True)):
        n, entry, seal = index[row['trial']]
        require(all(entry[k] == val for k, val in row.items()) and entry['full'] == full
                and entry['role'] == roles[slot] and entry['actions'] == 1, 'C11/C20 identity')
        x = load(base, entry)
        g = read_record(geo, n, seal, entry)
        v3, last = g['v3'][0], g['last'][0]
        tick = 48 if roles[slot] == 'reveal' else 24
        require(len(x['t_s']) == tick + 1 and v3['tick'] == last['tick'] == tick
                and g['v3_log']['ttl_ticks'] == 24 and not v3['unsupported']
                and not last['unsupported'] and not entry['uv'], 'V3 receipt')
        poses, paths = horizontal(x, entry['calibration']['up'])
        require(paths.shape == (1, 13, 3) and np.max(abs(paths[..., 2]-1.)) <= 1e-6,
                'horizontal single movement')
        batch.append((x, poses, paths[0]))
        cases.append(dict(**row, full=full, input_sha=entry['sha'], arrays=entry['arrays'],
                          geometry_sha=seal['sha'], role=roles[slot], tick=tick, v3=v3, last=last,
                          action=fingerprint({'request': x['request_cv'], 'time': x['t_s']})))
    require(cases[i]['full'] == cases[j]['full'] and cases[i]['v3'] == cases[j]['v3']
            and cases[i]['v3']['decision'] == 'REJECT', 'common prefix V3 anchor')
    require(all(np.allclose(batch[u][0][k], batch[v][0][k], atol=1e-6, rtol=0)
                for k in ('t_s', 'camera_cv', 'request_cv')), 'reveal plan and clock')
    for short in (i, j):
        for long in (u, v):
            check_prefix(batch[short][0], batch[long][0])
    require(cases[f['never']]['v3']['decision'] == 'UNKNOWN', 'unanchored control')
    # The short inputs and witnesses are identical. No matching of physical branches.
    anchor = cases[i]['v3']['source']
    for n in (u, v):
        cases[n]['review'] = review(batch[i], batch[n], anchor)
    return cases


def summarize(rows):
    counts = Counter(requests=len(rows), groups=len({r['group'] for r in rows}))
    for row in rows:
        for key in ('v3', 'last'):
            counts[key + '_' + row[key]['decision']] += 1
        if 'review' not in row:
            continue
        detail = row['review']
        counts['expired'] += int(detail['expired'])
        counts['old_strict'] += int(detail['old_sweep']['strict'])
        for arm, r in detail['arms'].items():
            counts[arm + '_' + r['state']] += 1
            counts[arm + '_' + r['update']] += 1
            counts[arm + '_reads'] += r['reads']
            counts[arm + '_with_strict'] += int(r['strict_hits'] > 0)
        for name in ('native', 'grid'):
            seq = detail['trace']
            for state in ('support', 'occluded', 'deeper'):
                first = next((p['frame'] for p in seq if p[name]['state'] == state), 'none')
                counts[f'trace_{name}_first_{state}_{first}'] += 1
        for when, seq in [('at48', detail['trace'][-1:]), ('any_tick', detail['trace'])]:
            counts[when + '_local_strict_no_grid'] += int(any(
                p['native']['strict_hits'] and not p['grid']['strict_hits'] for p in seq))
            counts[when + '_local_support_no_grid'] += int(any(
                p['native']['state'] == 'support' and p['grid']['state'] != 'support' for p in seq))
    return counts


def run(out, base, geo, audit):
    require(tuple(digest(p/'done.json') for p in (base, geo, audit)) == PARENTS, 'input seals')
    require((audit/'exit').read_text().strip() == '0', 'C20 exit')
    seals = json.loads((audit/'done.json').read_bytes())
    require(digest(audit/'observations.json') == seals['observations'], 'C20 observations')
    groups = json.loads((audit/'observations.json').read_bytes())['dev']
    index = {e['trial']: (n, e, s) for n, (e, s) in enumerate(
        zip(receipt(base), receipt(geo), strict=True)) if e['protocol'] == 'f1_control'
        and e['split'] == 'dev' and e['family'] == 'F1'}
    require(len(index) == 30 and len(groups) == 6 and
            {r['trial'] for g in groups for r in g['rows']} == set(index), 'full F1 dev scope')
    cases = []
    for i, group in enumerate(groups):
        cases.extend(read_group(group, base, geo, index))
        print('F1 control', i + 1, '/', len(groups), flush=True)
    require(len({c['group'] for c in cases}) == 6 and len({c['scene'] for c in cases}) == 6,
            'groups and scenes')
    pin = dump(out/'private.json', cases)
    require(digest(out/'private.json') == pin and digest(audit/'labels.json') == seals['labels'],
            'sealed observations before scoring')
    labels = json.loads((audit/'labels.json').read_bytes())['dev']
    require(set(labels) == set(index), 'label scope')
    buckets = defaultdict(list)
    scores = []
    for c in cases:
        label, = labels[c['trial']]
        require(label['cut'] == c['tick'], 'scoring clock')
        y = label['status']
        scores.append(dict(trial=c['trial'], status=y, cut=label['cut']))
        buckets[c['role'] + '/' + y].append(c)
    summary = {name: summarize(rows) for name, rows in buckets.items()}
    dump(out/'done.json', dict(inputs=PARENTS, details=pin, labels=dump(out/'scores.json', scores),
                               summary=dump(out/'summary.json', summary)))


if __name__ == '__main__':
    run(*map(Path, sys.argv[1:]))

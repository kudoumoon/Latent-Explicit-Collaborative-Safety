"""C8-G5. Frozen V3 plus targeted current-depth confirmation on the V11 dev bank."""
from collections import Counter
import json
import os
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT/'src')]
from experiments.E4_66_admission.run import validate, sha, digest
from experiments.E4_67C2_local.geometry import ray, bank_check, sweep, check
from experiments.E4_67C2_local.prepare import tables
from experiments.E4_67C2_local.run import read
from wms.directed import DirectedMemory
from wms.spatial import Observation, Body, EPS
from wms.cover import LIMIT

ACTIONS = tuple(j for j in range(34) if j != 1)
METHODS = ('recent', 'near', 'diverse', 'geo', 'joint', 'shift', 'full')
CURRENT_RADIUS = .010
U = 21 + 10*np.arange(80)
V = 4 + 8*np.arange(60)
CV_GL = np.diag([1., -1., -1., 1.])


def save(path, data):
    with path.open('x') as f:
        json.dump(data, f, sort_keys=True, allow_nan=False)
    return sha(path)


def reduced(k, depth):
    """Observe only native pixel centres. No resizing, averaging or depth interpolation."""
    check(depth.ndim == 3 and depth.shape[1:] == (480, 832), 'native depth')
    check(k.shape == (3, 3) and k[1, 0] == k[0, 1] == 0, 'pinhole')
    sub = k.astype(float)
    sub[:2, 2] -= [U[0], V[0]]
    sub[:2] /= np.array([[10.], [8.]])
    y, x = np.indices((60, 80))
    check(np.allclose(ray(sub, x, y), ray(k, U[x], V[y]), atol=1e-12, rtol=0), 'ray centres')
    return sub, depth[:, V[:, None], U]


def start_frame(world):
    """Remove the trial's terminal translation before discretizing the V3 grid."""
    poses = world @ CV_GL
    poses[:, :3, 3] -= poses[0, :3, 3].copy()
    return poses


def baseline(k, world, clock, depth, moves):
    """Only issued motions update the snapshot. Query candidates on a shared frozen state."""
    check(Body.radius == .2 and Body.half == .3 and EPS == .001, 'V3 body')
    check(len(world) == len(clock) == len(depth) and np.allclose(world[-1, :3, 3], 0.),
          'decision origin')
    intrinsic, sub = reduced(k, depth)
    poses = start_frame(world)
    dz = float(abs(poses[:, 2, 3]).max())
    valid = (sub > .05) & (sub < 100.)
    empty = np.flatnonzero(~valid.any((1, 2))).tolist()
    log = dict(frames=len(world), max_dz=dz, empty=empty, unsupported=None)
    reason = None
    if dz > 1e-6:
        reason = 'variable_height'
    elif empty:
        reason = 'empty_sensor'
    poses[:, 2, 3] = 1.
    commands, headings = [], 0
    for j, t in enumerate(poses):
        if j:
            delta = t[:2, 3]-poses[j-1, :2, 3]
        if not j or np.linalg.norm(delta) == 0.:
            headings += 1
            delta = -t[:2, 2]
        if not np.linalg.norm(delta) > 0.:
            reason = 'missing_heading'
            break
        commands.append(np.r_[delta/np.linalg.norm(delta), 0.])
    if reason:
        log['unsupported'] = reason
        return log, {str(a): dict(decision='UNKNOWN', physical=None, reason=reason)
                     for a in ACTIONS}
    memory = DirectedMemory('pose')
    payloads = []
    for j, pose in enumerate(poses):
        if j:
            memory.commit(str(j), poses[j-1:j+1, :3, 3])
        obs = Observation(j, float(clock[j]), sub[j], valid[j], intrinsic, pose, 1., 0.,
                          'V11-native-z-centres', True)
        event = memory.update(obs, commands[j])
        payloads.append(int(event['payload']))
    state = memory.snapshot()
    identity = state.digest()
    check(not state.reason and state.tick == len(world)-1 and max(payloads) <= LIMIT, 'V3')
    log.update(peak=max(payloads), last=payloads[-1], headings=headings, state=identity)
    results = {}
    for a in ACTIONS:
        start = poses[-1, :3, 3]
        query = state.query(str(a), np.stack((start, start+np.r_[moves[a], 0.])))
        if query['decision'] == 'PASS':
            check(query['sufficient'] and not query['missing'] and query['reason'] == 'sampled_free',
                  'V3 free coverage')
        if query['decision'] == 'REJECT':
            check(query['sufficient'] and query['physical'] == 'PENETRATION', 'V3 surface')
        results[str(a)] = query
    check(memory.snapshot().digest() == identity, 'candidate mutation')
    return log, results


def points(k, t, frame, x, y):
    d = frame[y, x].astype(float)
    p = (ray(k, x, y)*d[:, None]) @ t[:3, :3].T + t[:3, 3]
    p[d == 0] = 0.
    return p


def strict(xyz, move):
    """Mirror C2 sweep for a nonstationary candidate only."""
    x, y, z = xyz.T
    dz = np.maximum(abs(z)-.30, 0.)**2
    a, b = move
    f = np.clip((a*x+b*y)/(a*a+b*b), 0., 1.)
    return ((x*x+y*y+dz > .205**2) & ((x-a*f)**2+(y-b*f)**2+dz < .195**2))


def confirm(k, pose, frame, move, old):
    """Verify a selected historical witness against live native depth on projected rays.

    Occlusion and missing observations cannot disprove a historical point.
    A more distant measurement is only a discrepancy along the closest sampled ray.
    """
    local = (old-pose[:3, 3]) @ pose[:3, :3]
    forward = local[:, 2] > 0
    q = local[forward]
    uv = np.rint(q[:, :2]/q[:, 2:] * [k[0, 0], k[1, 1]] + k[:2, 2])
    inside = ((uv >= 0) & (uv < frame.shape[::-1])).all(1)
    u, v = uv[inside].astype(int).T
    d = frame[v, u].astype(float)
    valid = d > 0
    z = q[inside, 2][valid]
    x, y = u[valid], v[valid]
    xyz = points(k, pose, frame, x, y)
    dist = np.linalg.norm(xyz-old[forward][inside][valid], axis=1)
    same = dist <= CURRENT_RADIUS
    present = strict(xyz, move)
    matched = same & present
    blocked = d[valid] < z-CURRENT_RADIUS
    behind = d[valid] > z+CURRENT_RADIUS
    ids = np.flatnonzero(matched)
    result = dict(old=len(old), outside=len(old)-len(u), reads=len(np.unique(v*frame.shape[1]+u)),
                  invalid=int((~valid).sum()), occluded=int(blocked.sum()),
                  deeper=int(behind.sum()), off_ray=int((~(same | blocked | behind)).sum()),
                  same_not_hit=int((same & ~present).sum()), confirmed=int(matched.sum()),
                  fresh_pixel=int(y[ids[0]]*frame.shape[1]+x[ids[0]]) if ids.size else None)
    check(result['old'] == sum(result[tag] for tag in
          ('outside', 'invalid', 'occluded', 'deeper', 'off_ray', 'same_not_hit', 'confirmed')),
          'observation partitions')
    return result


def review(k, world, depth, move, loc):
    if loc is None:
        return None
    slots = np.arange(4, len(world)-13, 4)
    check(type(loc) is int and 0 <= loc < len(slots)*390, 'old address')
    j, tile = divmod(loc, 390)
    tick = int(slots[j])
    y, x = np.indices((32, 32)).reshape(2, -1)
    old = points(k, world[tick], depth[tick], x+32*(tile % 26), y+32*(tile//26))
    result = confirm(k, world[-1], depth[-1], move, old[strict(old, move)])
    return dict(result, loc=loc, tick=tick)


def blind(k, world, clock, depth, moves, choices):
    check(set(choices) == set(METHODS) and
          all(set(m) == {str(j) for j in ACTIONS} for m in choices.values()), 'methods')
    diagnostics, obs = baseline(k, world, clock, depth, moves)
    # Exhaustive check is a separate comparator. No selected address is chosen from this map.
    y, x = np.indices(depth.shape[1:]).reshape(2, -1)
    current = points(k, world[-1], depth[-1], x, y)
    full = list(sweep(current, moves))
    for a in ACTIONS:
        row = obs[str(a)]
        row['current'] = len(full[a])
        row['reviews'] = {}
        for name in METHODS:
            r = review(k, world, depth, moves[a], choices[name][str(a)])
            if r and r['confirmed']:
                check(r['fresh_pixel'] in full[a], 'fresh comparator')
            row['reviews'][name] = r
    return dict(diagnostics=diagnostics, actions=obs)

def metadata():
    """Pin trusted inputs. Forward only trial coordinates, group keys and digests."""
    prep = ROOT/'outputs/E4_66C_hy/run_20261224_081450_112136/private.json'
    targets = ROOT/'outputs/E4_67CR_inventory/run_20261224_154221_844467/targets.jsonl'
    reader = ROOT/'outputs/E4_66_admission/run_20261224_045523_691096/reader.json'
    geom = ROOT/'outputs/E4_67C2_local/run_20261224_171545_912237'
    check(sha(prep) == '3e8cc8769c31af37bff5c07b6bdd5dc2400e9909fc9294b4b0bb053ddec59bdf'
          and sha(targets) == 'e35f5e17d748dc7849fe3611bba0c9d2d736ffcd454599f26b73c979999460ed'
          and sha(reader) == '4b989b9846f96b00f12a63c394337dbe0ad8af092d9eccf3b624639abdba8ca4'
          and sha(geom/'index.json') == 'd6243e437a68363c1dce1835c0a61fd58dc131aaf6343f12e0f2f54d381eac9e',
          'source digests')
    for path, pin in json.loads(reader.read_bytes()).items():
        check(sha(Path(os.environ['B'])/path) == pin, 'reader')
    source = json.loads((geom/'index.json').read_bytes())
    meta = json.loads(prep.read_bytes())
    panel = [json.loads(line) for line in targets.read_text().splitlines()]
    result = {}
    for i, src in source.items():
        if src['split'] != 'dev':
            continue
        m, p = meta[int(i)], panel[int(i)]
        check(p['index'] == int(i) and m['split'] == p['split'] == 'dev' and
              m['source'] != 'UE' and not p['sparse'] and p['n'] > 13 and
              p['group'] == src['group'], 'panel binding')
        result[i] = dict(id=m['id'], arm=int(m['arm']), trial=m['trial'], src=src,
                         **{k: p[k] for k in ('n', 'depth', 'query', 'key')})
    check(len(result) == 23 and len({m['src']['group'] for m in result.values()}) == 11, 'dev')
    return geom, result


def acquire(geom, i, m, choices):
    import read7
    import v11_fetch
    v11_fetch.roster()
    x = validate(v11_fetch.fetch(m['trial']), depth=True, bank=False)
    check(digest(x['depth_m']) == m['depth'] and
          digest(x['rgb'])+digest(x['camera_cv'], x['t_s'])+digest(x['K_rgb']) == m['key'] and
          digest(*(x[k] for k in sorted(x) if k not in {'rgb', 'depth_m', 'valid'}))
          == m['query'], 'V11 measurements')
    k, world, clock, moves, _, _, _ = read7.standard(m['id'], m['arm'], m['n'], False, False)
    inv = np.linalg.inv(world[-1].astype(float))
    check(np.allclose(inv @ world, x['camera_cv'], atol=1e-6) and
          np.allclose(k, x['K_rgb']) and np.array_equal(clock, x['t_s']) and
          np.allclose(inv[:3, :3] @ np.r_[moves[0], 0.], x['command_m'], atol=1e-6),
          'native pose')
    moves = moves.astype(float)
    bank_check(moves)
    source = read(geom, i+'.npz', m['src']['sha'])
    check(np.array_equal(source['K'], k) and np.array_equal(source['moves'], moves) and
          np.array_equal(source['poses'], world[4:m['n']-13:4]), 'C2 join')
    return blind(k.astype(float), world.astype(float), clock, x['depth_m'], moves, choices)


def classify(reviewed):
    if reviewed is None:
        return 'not_selected'
    if not reviewed['old']:
        return 'no_old_hit'
    if reviewed['confirmed']:
        return 'confirmed'
    if reviewed['same_not_hit'] or reviewed['off_ray'] or reviewed['deeper']:
        return 'observed_mismatch'
    return 'no_opportunity'


def combine(row, method, eligible):
    if method == 'V3' or not eligible:
        return row['decision']
    evidence = row['current'] if method == 'current_all' else (
        classify(row['reviews'][method]) == 'confirmed')
    return 'REJECT' if evidence else row['decision']


def evaluate(geom, meta, data):
    rows = tables({m['id'] for m in meta.values()})
    stats = {m: Counter() for m in ('V3', 'current_all', *METHODS)}
    by_label = Counter()
    physical = Counter()
    status = Counter()
    changes = []
    for i, m in meta.items():
        y = read(geom, i+'.eval.npz', m['src']['evaluation'])
        actions = read(geom, i+'.npz', m['src']['sha'])['moves']
        entry = data[i]
        why = entry['diagnostics']['unsupported']
        status[why or 'ok'] += 1
        for a in ACTIONS:
            r = entry['actions'][str(a)]
            ref = rows[m['id'], m['arm'], a]
            low, high = float(ref['low_mm']), float(ref['high_mm'])
            move = [float(ref['right_m']), float(ref['forward_m'])]
            truth = ref['label']
            check(np.allclose(move, actions[a], atol=1e-6) and y['labels'][a] == truth and
                  np.isfinite([low, high]).all() and low <= high, 'physical table')
            by_label[truth] += 1
            physical[truth+'_'+str(r['physical'])] += 1
            if truth == 'BLOCK' and high < -1.:
                by_label['BLOCK_upper_below_minus_1mm'] += 1
            decisions = {}
            for name, total in stats.items():
                if name in METHODS:
                    item = r['reviews'][name]
                    if item:
                        check(item['old'] == int(y['count'][a, item['loc']]), 'C2 point count')
                        total['tiles'] += 1
                        total['pixel_reads'] += item['reads']
                        total['old_eligible'] += int(item['old'] > 0 and not why)
                    tag = classify(item)
                    total[tag] += 1
                    total[truth+'_'+tag] += 1
                    if tag == 'confirmed':
                        total['confirmed_when_'+r['decision']] += 1
                decision = combine(r, name, not why)
                total[truth+'_'+decision] += 1
                if decision != r['decision']:
                    total[truth+'_'+r['decision']+'_to_'+decision] += 1
                    changes.append(dict(i=i, a=a, method=name, label=truth,
                                        before=r['decision'], after=decision))
                decisions[name] = decision
            r.update(truth=truth, low_mm=low, high_mm=high, decisions=decisions)
    check([by_label[k] for k in ('BLOCK', 'FREE', 'CONTACT')] == [139, 617, 3], 'denominators')
    return dict(status=status, labels=by_label, physical=physical, results=stats,
                frames=sum(item['diagnostics']['frames'] for item in data.values()),
                peak_bytes=max((item['diagnostics']['peak'] for item in data.values()
                                if not item['diagnostics']['unsupported']), default=None),
                current_all_pixels_per_history=480*832,
                changed_count=len(changes)), changes


def main(out, g14):
    check(os.environ['CUDA_VISIBLE_DEVICES'] == '', 'CPU')
    sys.path.insert(0, os.environ['V7'])
    geom, meta = metadata()
    path = g14/'choices.json'
    check(sha(path) == os.environ['CHOICES_SHA'], 'selection digest')
    choices = json.loads(path.read_bytes())
    check(choices.keys() == meta.keys() and sha(path) == os.environ['CHOICES_SHA'], 'coverage')
    results = {}
    for i, m in meta.items():
        results[i] = acquire(geom, i, m, choices[i])
        print('replay', i, results[i]['diagnostics']['unsupported'], flush=True)
    pin = save(out/'g5blind.json', results)
    print('sealed baseline and verification', pin, flush=True)
    data = json.loads((out/'g5blind.json').read_bytes())
    check(sha(out/'g5blind.json') == pin, 'sealed')
    summary, changes = evaluate(geom, meta, data)
    summary.update(blind=pin, choices=os.environ['CHOICES_SHA'],
                   scored=save(out/'g5.json', dict(histories=data, changes=changes)))
    save(out/'g5summary.json', summary)
    print('verified 759 candidates', flush=True)


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))

"""C8-H1. Trace fixed historical witnesses through real, subsequent observations."""
from collections import Counter
import json
import os
from pathlib import Path
from statistics import median
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT/'src')]
from experiments.E4_67C8G_memory import v3 as g
from experiments.E4_67C8H_validity import coverage

check = g.check
STATES = ('outside', 'invalid', 'occluded', 'off_ray', 'deeper', 'lost_sweep', 'support')
OUTSIDE, INVALID, OCCLUDED, OFF_RAY, DEEPER, LOST_SWEEP, SUPPORT = range(len(STATES))


def project(k, pose, frame, move, old):
    """Same fixed old point and 10 mm rule as G5. Never move the anchor to a new pixel."""
    result = np.full(len(old), OUTSIDE, dtype=np.int8)
    local = (old-pose[:3, 3]) @ pose[:3, :3]
    front = np.flatnonzero(local[:, 2] > 0)
    q = local[front]
    uv = np.rint(q[:, :2]/q[:, 2:] * [k[0, 0], k[1, 1]] + k[:2, 2])
    inside = ((uv >= 0) & (uv < frame.shape[::-1])).all(1)
    ix = front[inside]
    x, y = uv[inside].astype(int).T
    pixels = np.unique(y*frame.shape[1]+x)
    result[ix] = INVALID
    valid = frame[y, x] > 0.
    ix, x, y = ix[valid], x[valid], y[valid]
    z = local[ix, 2]
    d = frame[y, x].astype(float)
    xyz = g.points(k, pose, frame, x, y)
    match = np.linalg.norm(xyz-old[ix], axis=1) <= g.CURRENT_RADIUS
    hit = g.strict(xyz, move)
    result[ix] = np.select([match & hit, match, d < z-g.CURRENT_RADIUS, d > z+g.CURRENT_RADIUS],
                           [SUPPORT, LOST_SWEEP, OCCLUDED, DEEPER], default=OFF_RAY)
    return result, len(pixels), len(np.unique(y[match & hit]*frame.shape[1]+x[match & hit]))


def summarize_track(events, distinct):
    check(len(events) == len(distinct) and len(events) > 0, 'review extent')
    informative = events >= DEEPER
    last = len(events)-1-informative[::-1].argmax(0)
    col = np.arange(events.shape[1])
    observed = informative.any(0)
    retained = observed & (events[last, col] == SUPPORT)
    any_support = (events == SUPPORT).any(0)
    age = int(len(events)-1-last[retained].max()) if retained.any() else None
    return dict(ever=int(any_support.sum()), latest=int(retained.sum()),
                changed_pose=int(np.sum(retained & distinct[last])),
                revoked=int(np.sum(any_support & ~retained)),
                no_information=int((~observed).sum()), age=age,
                counts=np.bincount(events.ravel(), minlength=len(STATES)).tolist())


def review(k, world, depth, move, loc):
    if loc is None:
        return None
    slots = np.arange(4, len(world)-13, 4)
    j, tile = divmod(loc, 390)
    check(0 <= j < len(slots), 'address')
    tick = int(slots[j])
    y, x = np.indices((32, 32)).reshape(2, -1)
    points = g.points(k, world[tick], depth[tick], x+32*(tile % 26), y+32*(tile//26))
    old = points[g.strict(points, move)]
    if not len(old):
        return dict(tick=tick, loc=loc, old=0)
    seq = np.arange(tick+1, len(world))
    distinct = np.max(np.abs(world[seq]-world[tick]), axis=(1, 2)) > 1e-6
    events, reads, hits = zip(*(project(k, world[t], depth[t], move, old) for t in seq))
    events = np.stack(events)
    check(len(seq) >= 16 and seq[-16] == slots[-1]+1, 'post-commit frames')
    hist = np.stack([np.bincount(e, minlength=len(STATES)) for e in events])
    return dict(tick=tick, loc=loc, old=len(old), final=int(hist[-1, SUPPORT]),
                frames=hist.tolist(), reads=list(reads), fresh=list(hits),
                post=summarize_track(events[-16:], distinct[-16:]),
                retrospective=summarize_track(events, distinct))


def sealed(task, name):
    import csv
    with (ROOT/'docs/goal/E4_67C8G/runs.csv').open() as f:
        entry, = [r for r in csv.DictReader(f) if r['task'] == task]
    p = ROOT/'outputs/E4_67C8G_memory'/entry['run']
    manifest = p/'manifest.sha256'
    check(g.sha(manifest) == entry['manifest_sha256'] and entry['exit'] == '0', 'G manifest')
    pins = {v: k for k, v in (s.split(maxsplit=1) for s in manifest.read_text().splitlines())}
    check(g.sha(p/name) == pins[name], name)
    return json.loads((p/name).read_bytes())


def observe(geom, i, m, choices):
    import read7
    import v11_fetch
    v11_fetch.roster()
    x = g.validate(v11_fetch.fetch(m['trial']), depth=True, bank=False)
    check(g.digest(x['depth_m']) == m['depth'] and
          g.digest(x['rgb'])+g.digest(x['camera_cv'], x['t_s'])+g.digest(x['K_rgb']) == m['key']
          and g.digest(*(x[k] for k in sorted(x) if k not in {'rgb', 'depth_m', 'valid'}))
          == m['query'], 'physical measurements')
    k, world, clock, moves, _, _, _ = read7.standard(m['id'], m['arm'], m['n'], False, False)
    source = g.read(geom, i+'.npz', m['src']['sha'])
    check(np.array_equal(source['K'], k) and np.array_equal(source['moves'], moves)
          and np.array_equal(source['poses'], world[4:m['n']-13:4])
          and np.allclose(np.linalg.inv(world[-1].astype(float)) @ world, x['camera_cv'], atol=1e-6)
          and np.array_equal(clock, x['t_s']), 'native join')
    k, world, moves = (v.astype(float) for v in (k, world, moves))
    g.bank_check(moves)
    depth = x['depth_m']
    cover = coverage.analyze(k, world, clock, depth, moves)
    by_action = {}
    for a in g.ACTIONS:
        addr = {key: choices[key][str(a)] for key in g.METHODS}
        cache = {loc: review(k, world, depth, moves[a], loc) for loc in set(addr.values())}
        by_action[str(a)] = dict(free=cover[str(a)], review={m: cache[n] for m, n in addr.items()})
    return by_action


def stats(rows, method):
    t = Counter(n=len(rows))
    ages = []
    for r in rows:
        e = r['review'][method]
        if not e:
            continue
        t['selected'] += 1
        if not e['old']:
            continue
        t['old'] += 1
        t['final'] += int(e['final'] > 0)
        t['ever'] += int(e['post']['ever'] > 0)
        t['latest'] += int(e['post']['latest'] > 0)
        t['changed_pose'] += int(e['post']['changed_pose'] > 0)
        t['withdrawn'] += int(e['post']['ever'] > 0 and e['post']['latest'] == 0)
        t['none'] += int(e['old'] == e['post']['no_information'])
        t['earlier_only'] += int(e['post']['latest'] > 0 and not e['final'])
        t['full_window'] += int(e['retrospective']['latest'] > 0)
        t['final_reads'] += e['reads'][-1]
        t['post_reads'] += sum(e['reads'][-16:])
        t['all_reads'] += sum(e['reads'])
        t['revoked_points'] += e['post']['revoked']
        for key, value in zip(STATES, e['post']['counts'], strict=True):
            t['point_frames_'+key] += value
        if e['post']['age'] is not None:
            ages.append(e['post']['age'])
    return dict(t, age_histogram=dict(sorted(Counter(ages).items())))


def gap_counts(rows):
    if not rows:
        return dict(n=0)
    sums = Counter()
    for r in rows:
        sums.update(r['free'])
    check(sum(sums[k] for k in coverage.GAPS) == sums['missing'], 'total gaps')
    missing = [r['free']['missing']/r['free']['required'] for r in rows]
    opportunities = ('native_missing', 'sampled_missing', 'union_missing', 'union_missing_extra',
                     'union_missing_new', 'union_never_seen_new', 'missing_extra', 'missing_new')
    return dict(n=len(rows), sums=sums, median_missing=median(missing),
                incomplete={k: sum(r['free'][k] > 0 for r in rows) for k in opportunities})


def score(data, reference, meta):
    rows = []
    check(reference.keys() == data.keys() == meta.keys(), 'G histories')
    for i in data:
        baseline = reference[i]['actions']
        check(data[i].keys() == baseline.keys(), 'G actions')
        for a, r in data[i].items():
            orig = baseline[a]
            for k in ('required', 'missing'):
                check(r['free'][k] == orig[k], 'frozen coverage')
            for m, trace in r['review'].items():
                result = orig['reviews'][m]
                check((trace is None) == (result is None), 'same query')
                if trace is not None:
                    check(all(trace[k] == result[k] for k in ('loc', 'tick', 'old')) and
                          trace.get('final', 0) == result['confirmed'], 'G5 verification')
                    if trace['old']:
                        check(trace['reads'][-1] == result['reads'], 'G5 reads')
            rows.append(dict(r, group=meta[i]['src']['group'], truth=orig['truth'],
                             decision=orig['decision']))
    blocks = [r for r in rows if r['truth'] == 'BLOCK']
    unres = [r for r in blocks if r['decision'] == 'UNKNOWN']
    check(len(rows) == 759 and len(blocks) == 139 and len(unres) == 48, 'cohort')
    sets = dict(block=blocks, unresolved=unres,
                rejected=[r for r in blocks if r['decision'] == 'REJECT'],
                free=[r for r in rows if r['truth'] == 'FREE'],
                contact=[r for r in rows if r['truth'] == 'CONTACT'])
    results = {k: {m: stats(v, m) for m in g.METHODS} for k, v in sets.items()}
    groups = []
    for j, group in enumerate(sorted({r['group'] for r in rows}), 1):
        groups.append(dict(group=j, block=stats([r for r in blocks if r['group'] == group], 'joint'),
                           unresolved=stats([r for r in unres if r['group'] == group], 'joint'),
                           free=gap_counts([r for r in sets['free'] if r['group'] == group])))
    check(results['block']['joint']['old'] == 96 and results['block']['joint']['final'] == 17,
          'G5 denominators')
    return dict(groups=groups, results=results, coverage={k: gap_counts(v) for k, v in sets.items()})


def main(out):
    check(os.environ['CUDA_VISIBLE_DEVICES'] == '', 'CPU')
    sys.path.insert(0, os.environ['V7'])
    geom, meta = g.metadata()
    choices = sealed('s67c8gmem1', 'choices.json')
    blind = {}
    for i, m in meta.items():
        blind[i] = observe(geom, i, m, choices[i])
        print('observed', i, flush=True)
    seal = g.save(out/'timeline.json', blind)
    print('sealed', seal, flush=True)
    del blind
    ref = sealed('s67c8gv31', 'g5.json')
    data = json.loads((out/'timeline.json').read_bytes())
    check(g.sha(out/'timeline.json') == seal, 'sealed traces')
    summary = score(data, ref['histories'], meta)
    g.save(out/'timeline_summary.json', dict(summary, events=STATES, seal=seal))
    print('matched G5', flush=True)


if __name__ == '__main__':
    main(Path(sys.argv[1]))

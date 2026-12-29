"""Eligibility audit. Real tracked head centres, hypothetical observer moves and disk radii."""
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np

from experiments.E4_02_history.analyze import check, digest, records
from . import geometry as geo
from .acquire import MD5


def read(path):
    raw = path.read_bytes()
    check(hashlib.md5(raw).hexdigest() == MD5[path.name], 'input checksum')
    tracks = defaultdict(dict)
    at = defaultdict(list)
    rows = raw.decode().splitlines()
    check(rows[0] == 'ped_no;group_no;time;x;y;theta', 'fields')
    for line in rows[1:]:
        person, _, t, x, y, theta = map(float, line.split(';'))
        tick = round(t*10)
        check(person.is_integer() and abs(tick-t*10) < 1.e-5
              and tick not in tracks[person] and np.isfinite([x, y, theta]).all(), 'clock/track')
        tracks[person][tick] = (x, y, theta)
        if tick % 20 == 0:
            at[tick].append(person)
    cos = []
    for tr in tracks.values():
        for tick, (x, y, theta) in tr.items():
            if tick-5 in tr:
                old_x, old_y, _ = tr[tick-5]
                delta = np.array((x-old_x, y-old_y))
                length = geo.norm(delta)
                if length >= .25:
                    cos.append(float(geo.local(delta, theta)[0]/length))
    meta = dict(measurements=len(rows)-1, people=len(tracks), samples=len(cos),
                median_cos=float(np.median(cos)) if cos else None,
                aligned=bool(cos and np.median(cos) > 0.), sha256=digest(raw))
    return tracks, at, meta


def enumerate_pairs(tracks, at, counts):
    for t in sorted(at):
        people = sorted(at[t])
        before = [p for p in people if all(k in tracks[p] for k in range(t-10, t+1))]
        full = [p for p in before if all(k in tracks[p] for k in range(t+1, t+11))]
        n, m = len(people), len(before)
        counts['all'] += n*(n-1)
        counts['no_history'] += n*(n-1)-m*(m-1)
        counts['no_future'] += (m-len(full))*(m-1)
        for a in before:
            for b in full:
                if a != b:
                    yield (t, a, b), [tracks[a][k] for k in range(t-10, t+1)], [
                        tracks[b][k][:2] for k in range(t-10, t+11)]


def pairs(batch, counts, distinct):
    keys, observer, target = zip(*batch)
    obs, other = np.array(observer), np.array(target)
    past = other[:, :11]-obs[:, :, :2]
    history = geo.distance(past)
    rays = geo.local(past[:, [0, 5]], obs[:, [0, 5], 2])
    clearance = geo.halfplanes(rays, 45.).min(-1)
    visible = clearance >= 0.
    valid = (history > .401) & visible.any(-1)
    counts['initial_overlap'] += int((history <= .401).sum())
    counts['no_sighting'] += int(((history > .401) & ~visible.any(-1)).sum())
    if not valid.any():
        return
    obs, other = obs[valid], other[valid]
    ids = np.flatnonzero(valid)
    start = obs[:, -1, :2]
    yaw = obs[:, -1, 2]
    old = geo.local(other[:, [0, 5]]-start[:, None], yaw[:, None])
    static, velocity = geo.forecast(old, visible[valid])
    # The following uses hidden continuation only in the offline evaluator.
    xy = geo.local(other[:, 10:]-start[:, None], yaw[:, None])
    relative = xy[:, None]-geo.candidates()[None]
    d = geo.distance(relative)
    truth = geo.state(d)
    sight = geo.cone(relative)
    wide = geo.cone(relative, 65.)
    endpoint = geo.point_cone(relative[:, :, [0, -1]], 45.).min(axis=(1, 2))
    current = geo.point_cone(xy[:, 0], 45.)
    narrow = geo.halfplanes(rays[valid], 25.).min(-1)
    for j, idx in enumerate(ids):
        y = ''.join(truth[j])
        row = dict(truth=y, static=''.join(static[j]), velocity=''.join(velocity[j]),
                   seen=visible[idx].tolist(), current=float(current[j]), endpoints=float(endpoint[j]),
                   d=d[j].tolist(), cone=sight[j].tolist(), wide=wide[j].tolist(),
                   history=float(history[idx]), old=clearance[idx].tolist(), narrow=narrow[j].tolist())
        level = 'eligible'
        if y in ('PF', 'FP'):
            hit = y.index('P')
            clip, time = geo.to_contact(relative[j, hit])
            row.update(first_contact=time, limited=min(float(geo.cone(clip)), float(sight[j, 1-hit])))
            if sight[j].min() > .2:
                level = 'strict'
        for key in set(['eligible', level]):
            tick, a, b = keys[idx]
            distinct[key]['anchors'].add(tick)
            distinct[key]['observers'].add(a)
            distinct[key]['targets'].add(b)
        yield row


def category(y, prediction):
    if prediction == 'UU':
        return 'unknown'
    if prediction == y:
        return 'exact'
    flags = prediction.count('P')
    if flags == 0:
        return 'neither_pen'
    if flags == 2:
        return 'both_pen'
    return 'reversed' if prediction.index('P') != y.index('P') else 'correct_side_contact'


def margins(row):
    d = row['d']
    collision = min(.399-min(d), max(d)-.401)
    h = min(collision, row['history']-.401)
    delta = min(h, max(row['old']), min(row['cone'])-.2)
    angle = min(h, max(row['narrow']), min(row['wide'])-.2)
    check(angle <= delta+1e-10 and delta <= .0995+1e-10, 'joint margin')
    return collision, max(0., delta), max(0., angle)


def summary(rows):
    mixed = [r for r in rows if r['truth'] in ('PF', 'FP')]
    strict = [r for r in mixed if min(r['cone']) > .2]
    for r in mixed:
        check(min(r['cone']) <= r['limited']+1e-10 <= r['current']+2e-10
              and min(r['cone']) <= r['endpoints']+1e-10 <= r['current']+2e-10,
              'containment')
    values = [margins(r) for r in strict]

    def dist(xs):
        return np.percentile(xs, [0, 25, 50, 75, 100]).tolist() if xs else None

    return dict(eligible=len(rows), table=Counter(r['truth'] for r in rows), mixed=len(mixed),
                current=sum(r['current'] > .2 for r in mixed),
                endpoints=sum(r['endpoints'] > .2 for r in mixed),
                to_contact=sum(r['limited'] > .2 for r in mixed),
                strict=len(strict), strict_table=Counter(r['truth'] for r in strict),
                margin=dist([x[1] for x in values]), angular_margin=dist([x[2] for x in values]),
                margin_positive=sum(x[1] > 0 for x in values),
                angular_positive=sum(x[2] > 0 for x in values),
                labels_20cm=sum(x[0] > .2 for x in values),
                labels_20cm_all=sum(margins(r)[0] > .2 for r in mixed),
                static=Counter(category(r['truth'], r['static']) for r in strict),
                velocity=Counter(category(r['truth'], r['velocity']) for r in strict),
                double_seen=sum(all(r['seen']) for r in strict),
                wrong_velocity=sum(all(r['seen']) and r['velocity'] != r['truth'] for r in strict))


def site(folder, name, file):
    tracks, at, meta = read(folder/name)
    counts = Counter()
    distinct = {k: {f: set() for f in ('anchors', 'observers', 'targets')} for k in ('eligible', 'strict')}
    block = []
    n = 0
    def flush(batch):
        nonlocal n
        for row in pairs(batch, counts, distinct):
            print(json.dumps(row, allow_nan=False, separators=(',', ':')), file=file)
            n += 1
    for item in enumerate_pairs(tracks, at, counts):
        block.append(item)
        if len(block) == 1024:
            flush(block)
            block.clear()
    if block:
        flush(block)
    check(counts['all'] == sum(counts[k] for k in ('no_history', 'no_future', 'initial_overlap',
                                                   'no_sighting'))+n, 'coverage')
    return dict(source=meta, eligibility=dict(counts), rows=n,
                distinct={k: {f: len(group) for f, group in table.items()} for k, table in distinct.items()})


def aggregate(root):
    meta = json.loads((root/'sources.json').read_text())
    all_rows, sites = [], {}
    for i, name in enumerate(k for k in MD5 if k.endswith('_trajs.txt')):
        group = records(root/f'site_{i:02d}.jsonl')
        check(len(group) == meta[name]['rows'], 'row count')
        sites[name] = summary(group)
        all_rows.extend(group)
    return dict(sites=sites, total=summary(all_rows),
                calibrated_sites=sum(s['source']['aligned'] for s in meta.values()),
                strict_sites=sum(s['strict'] > 0 for s in sites.values()),
                velocity_error_sites=sum(s['wrong_velocity'] > 0 for s in sites.values()))


def run(folder, out):
    out.mkdir()
    names = [k for k in MD5 if k.endswith('_trajs.txt')]
    parsed = {}
    for i, name in enumerate(names):
        with (out/f'site_{i:02d}.jsonl').open('x') as file:
            parsed[name] = site(folder, name, file)
        print('processed', name, flush=True)
    with (out/'sources.json').open('x') as handle:
        print(json.dumps(parsed, indent=2, allow_nan=False), file=handle)
    with (out/'summary.json').open('x') as handle:
        print(json.dumps(aggregate(out), indent=2, allow_nan=False), file=handle)


if __name__ == '__main__':
    root = Path(sys.argv[1])
    if sys.argv[2:] == ['check']:
        check(aggregate(root) == json.loads((root/'summary.json').read_text()), 'recount')
        print('recount OK')
    else:
        check(len(sys.argv) == 2, 'mode')
        run(Path(os.environ['LYON']), root)

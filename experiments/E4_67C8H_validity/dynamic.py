"""C8-H dynamic controls. Score only sealed C5 geometry and C4 observation aliases."""
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np

from docs.goal.M2_EVIDENCE_ROLES.verify import archive
from experiments.E4_67C2_local.run import check, sha
from experiments.E4_67C4_safety.fixtures import K, F, Body, EPS, LENGTHS, STATES
from experiments.E4_67C5_value.panel import EVENTS

MARGIN = .010
METHODS = ('V3', 'old', 'same', 'tile', 'full')
TRUTH = ('PENETRATION', 'FREE', 'CONTACT')
OUTCOMES = ('REJECT', 'PASS', 'UNKNOWN')


def save(path, data):
    with path.open('x') as stream:
        json.dump(data, stream, sort_keys=True, allow_nan=False)
    return sha(path)


def pixel_changes(old, new, before, after):
    """Compare the same rays. A newly visible background alone cannot clear a path."""
    check(old.shape == new.shape == before.shape == after.shape, 'shape')
    check(np.isfinite(old).all() and np.isfinite(new).all(), 'nonfinite')
    check((old[before] > 0).all() and (new[after] > 0).all(), 'missing penetration point')
    diff = new-old
    valid = before & (new > 0)
    aligned = valid & (np.abs(diff) <= MARGIN)
    parts = dict(missing=before & ~valid, farther=valid & (diff > MARGIN),
                 nearer=valid & (diff < -MARGIN), same=aligned & after, outside=aligned & ~after)
    counts = {k: int(v.sum()) for k, v in parts.items()}
    check(sum(counts.values()) == before.sum(), 'pixel partition')
    return dict(old=int(before.sum()), tile=int(after.sum()), **counts)


def decisions(base, signals):
    check(base in OUTCOMES, 'prior')
    return {k: 'REJECT' if k != 'V3' and signals[k] else base for k in METHODS}


def components(depth, u, v):
    # C5 cameras at ticks 4/8 both look along +y from (0, -.3, 1).
    x = (u-K[0, 2])*depth/F
    y = depth-.30
    z2 = np.maximum(0., np.abs((v-K[1, 2])*depth/F)-Body.half)**2
    return x, y, z2


def crosses(points, axis, length):
    x, y, z2 = points
    t = np.clip(x*axis[0]+y*axis[1], 0., length)
    return (x-axis[0]*t)**2+(y-axis[1]*t)**2+z2 < (Body.radius-EPS)**2


def blind_queries(pack, entries, panel, states):
    y, x = np.indices((480, 832))
    rows = []
    for i, (item, rec, feature) in enumerate(zip(entries, panel, states, strict=True)):
        cam, obs, fresh = pack/'numeric'/f'{i:03d}.npz', pack/f'{i:03d}.npz', pack/f'new{i:03d}.npz'
        check(rec['i'] == i and sha(cam) == item['file'] and sha(obs) == rec['obs']
              and sha(fresh) == rec['audit'], 'C5 source')
        with np.load(cam, allow_pickle=False) as c, np.load(obs, allow_pickle=False) as o, \
                np.load(fresh, allow_pickle=False) as z:
            pose = c['camera_cv'][4]
            check(np.array_equal(pose, c['camera_cv'][8]) and np.array_equal(c['K_rgb'], K)
                  and np.allclose(pose[:3], [[1, 0, 0, 0], [0, 0, 1, -.3], [0, -1, 0, 1]],
                                  atol=1e-12, rtol=0), 'C5 registration')
            old, new = o['old'].astype(float), z['fresh'].astype(float)
            loc, axes = o['loc'], o['axes']
        check(loc.tolist() == feature['loc'] and np.isfinite(new).all()
              and (new > 0).all() and new.shape == old.shape == (480, 832), 'C5 observations')
        points = components(new, x, y)
        for s, axis in enumerate(axes):
            row, col = divmod(int(loc[s]), 26)
            uv = np.s_[row*32:(row+1)*32, col*32:(col+1)*32]
            local = components(old[uv], x[uv], y[uv])
            for j, length in enumerate(LENGTHS):
                before = crosses(local, axis, length)
                after = crosses(points, axis, length)
                signals = pixel_changes(old[uv], new[uv], before, after[uv])
                signals['full'] = int(after.sum())
                check(signals['old'] == feature['E'][s][12+j], 'C5 old count')
                result = decisions(feature['query'][s][j]['decision'], signals)
                rows.append(dict(i=i, side=s, j=j, signals=signals, decisions=result))
    check(len(rows) == 1008, 'C5 denominator')
    return rows


def tabulate(rows):
    counts = Counter()
    table = {k: Counter({y+'_'+z: 0 for y in TRUTH for z in OUTCOMES}) for k in METHODS}
    n = Counter()
    for row in rows:
        y, d, s = row['truth'], row['decisions'], row['signals']
        for k, v in d.items():
            table[k][y+'_'+v] += 1
        counts.update({k: int(v > 0) for k, v in s.items()})
        n.update(s)
        counts['full_outside_tile'] += int(bool(s['full']) and not s['tile'])
        counts['old_no_same'] += int(bool(s['old']) and not s['same'])
        counts['old_no_same_full'] += int(bool(s['old']) and not s['same'] and bool(s['full']))
        counts['old_all_farther'] += int(0 < s['old'] == s['farther'])
        counts['old_all_farther_full'] += int(0 < s['old'] == s['farther'] and bool(s['full']))
        counts['full_no_same'] += int(bool(s['full']) and not s['same'])
    return dict(actions=len(rows), histories=len({r['i'] for r in rows}),
                layouts=len({r['group'] for r in rows}), counts=counts, pixels=n, decisions=table)


def score_visible(rows, labels, panel):
    parts = defaultdict(list)
    for row in rows:
        i, s, j = row['i'], row['side'], row['j']
        a, b = labels[i], panel[i]
        event = a['event']
        check(event == b['event'] == EVENTS[i % 7] and a['group'] == b['group'] == i//7
              and row['signals']['tile'] == a['tiles'][s]['count'][j], 'C5 aligned')
        y = a['truth'][s][j]
        check(y in TRUTH and y == b['y'][s][j], 'truth')
        arm = 'static' if event == 'static' else event[:-1]+('_own' if int(event[-1]) == s
                                                               else '_other')
        row.update(truth=y, event=event, group=i//7, length=LENGTHS[j])
        for key in ('all', arm, f'layout_{i//7:02d}', f'side_{s}', f'length_{j}'):
            parts[key].append(row)
    summary = {k: tabulate(v) for k, v in parts.items()}
    base = summary['all']['decisions']
    check(base['V3']['PENETRATION_PASS'] == 28 and base['V3']['FREE_PASS'] == 568
          and base['V3']['CONTACT_PASS'] == 44 and base['tile']['PENETRATION_PASS'] == 4
          and summary['move_own']['counts']['full_outside_tile'] == 20, 'C5 reference')
    return summary


def ambiguity(cells):
    """Equal weight per version of each observed action, without fitting a rule."""
    contested = [cell for cell in cells if 0 < sum(cell) < len(cell)]
    return dict(units=len(cells), versions=sum(map(len, cells)), conflicts=len(contested),
                forced_unknown=sum(map(len, contested)),
                binary_errors_at_least=sum(min(sum(v), len(v)-sum(v)) for v in contested))


def unobserved():
    folder, items = archive('C4', 'safety', 's67c4scene1', 'index.json')
    check(sha(folder/'truth.json') ==
          'af4e8dd9cfe079b95a4da961eba91aa728157dcfed2560521cafc90aecd7b9a6', 'C4 pin')
    groups = defaultdict(list)
    for entry in json.loads((folder/'truth.json').read_bytes()):
        if not entry['seen']:
            groups[entry['group']].append(entry)
    check(len(groups) == 18 and len(items) == 108, 'C4 coverage')
    cells, pairs, audit = [], [], []
    for group, variants in sorted(groups.items()):
        check(tuple(v['state'] for v in variants) == STATES and
              len({(v['i'], v['digest'], v['obs']) for v in variants}) == 1, 'C4 aliases')
        r = variants[0]
        i = r['i']
        cam, obs = folder/'numeric'/f'{i:03d}.npz', folder/f'{i:03d}.npz'
        check(sha(cam) == items[i]['file'] and sha(obs) == r['obs'], 'C4 observations')
        digest = hashlib.sha256()
        with np.load(cam, allow_pickle=False) as c, np.load(obs, allow_pickle=False) as p:
            for data in (c['rgb'], p['dep'], p['high'], c['camera_cv'], c['K_rgb']):
                digest.update(data.tobytes())
        check(digest.hexdigest() == r['digest'], 'C4 identical inputs')
        for s in range(2):
            for j, length in enumerate(LENGTHS):
                labels = [v['truth'][s][j] for v in variants]
                check(set(labels) <= set(TRUTH), 'C4 label')
                pen = [int(y == 'PENETRATION') for y in labels]
                cells.append(pen)
                pairs.append([pen[0], pen[1+s]])
                audit.append(dict(group=group, i=i, side=s, length=length, labels=labels))
    return audit, dict(layouts=len(groups), five=ambiguity(cells), static_removed=ambiguity(pairs))


def main(out):
    check(os.environ['CUDA_VISIBLE_DEVICES'] == '', 'CPU only')
    pack, entries = archive('C5', 'value', 's67c5panel1', 'index.json')
    geo, receipt = archive('C5', 'value', 's67c5geo1', 'index.json')
    check(sha(pack/'panel.json') ==
          'a4a3e17f3e081d347680b0eb88b32913fb5c86babb2dc2eb5a1523f3505e6740'
          and sha(geo/'features.json') == receipt['features'], 'C5 pins')
    panel = json.loads((pack/'panel.json').read_bytes())
    # The C5 manifest also holds labels. Only indices and file hashes enter the replay.
    ids = [{k: r[k] for k in ('i', 'obs', 'audit')} for r in panel]
    states = json.loads((geo/'features.json').read_bytes())
    rows = blind_queries(pack, entries, ids, states)
    pin = save(out/'dynamic_blind.json', rows)
    print('sealed C5 decisions', pin, flush=True)
    check(sha(geo/'labels.json') == receipt['labels'], 'C5 labels')
    visible = score_visible(rows, json.loads((geo/'labels.json').read_bytes()), panel)
    records, blind = unobserved()
    digest = save(out/'dynamic.json', dict(visible=rows, blind=records))
    save(out/'dynamic_summary.json', dict(visible=visible, blind=blind, pre=pin, scored=digest))
    print('C5 and C4 coverage', visible['all']['actions'], blind['five']['units'], flush=True)


if __name__ == '__main__':
    main(Path(sys.argv[1]))

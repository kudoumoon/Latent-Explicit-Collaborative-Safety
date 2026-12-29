"""Post hoc counts only. No new predictions, fitting, thresholds or decisions."""
from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np


HERE = Path(__file__).resolve().parent


def check(ok, name):
    if not ok:
        raise ValueError(name)


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def load(folder, record, name):
    job = folder/record['run']
    manifest = job/'manifest.sha256'
    check(record['exit'] == '0' and digest(manifest) == record['manifest_sha256'], name)
    pins = {v: k for k, v in (s.split(maxsplit=1) for s in manifest.read_text().splitlines())}
    path = job/name
    check(digest(path) == pins[name], name)
    return path


def select(scores, rows, subset):
    unique = sorted({(r['i'], r['side']) for r in subset})
    actions = [(r['i'], r['side']) for r in subset]
    result = dict(actions=len(actions), sides=len(unique), layouts=len({i//7 for i, _ in unique}),
                  families=len({i//28 for i, _ in unique}), methods={})
    for name in scores:
        def right(key):
            return int(np.argmax(rows[key]['scores'][name]) == rows[key]['target'])
        result['methods'][name] = dict(right_actions=sum(map(right, actions)),
                                       right_sides=sum(map(right, unique)))
    return result


def paired(scores, rows, keys):
    result = dict(n=len(keys), layouts=len({g for g, _ in keys}), methods={})
    for name in scores:
        c = Counter(both=0, move=0, remove=0, wins=0, ties=0)
        for k in keys:
            a, b = (np.asarray(rows[k, target]['scores'][name]) for target in (1, 2))
            d = (b[2]-b[1])-(a[2]-a[1])
            c['both'] += int(a.argmax() == 1 and b.argmax() == 2)
            c['move'] += int(b.argmax() == 2)
            c['remove'] += int(a.argmax() == 1)
            c['wins'] += int(d > 0)
            c['ties'] += int(d == 0)
        result['methods'][name] = c
    return result


def cross(dynamic, predictions, data):
    rows = {(r['i'], r['side']): r for r in predictions}
    matched = {((r['group'], r['side']), r['target']): r for r in predictions if r['target']}
    check(len(rows) == 336 and len(matched) == 96 and len(dynamic) == 1008, 'alignment')
    scores = predictions[0]['scores'].keys()
    for r in dynamic:
        p = rows[r['i'], r['side']]
        check((p['event'], p['group']) == (r['event'], r['group']), 'side join')
    far = [r for r in dynamic if 0 < r['signals']['old'] == r['signals']['farther']]
    hazardous = [r for r in far if r['truth'] == 'PENETRATION']
    removed = [r for r in far if r['truth'] != 'PENETRATION']
    check(all(rows[r['i'], r['side']]['target'] == label for label, subset in
              [(1, removed), (2, hazardous)] for r in subset), 'event alignment')
    sets = dict(far_removed=removed, far_moved=hazardous,
                outside=[r for r in dynamic if r['signals']['full'] and not r['signals']['tile']])
    for m in ('V3', 'same', 'tile'):
        sets['miss_'+m] = [r for r in dynamic if r['truth'] == 'PENETRATION'
                           and r['decisions'][m] == 'PASS']
    subsets = {k: select(scores, rows, subset) for k, subset in sets.items()}
    keys = sorted({k for k, _ in matched})

    def equal_features(k, channel):
        a, b = (matched[k, t] for t in (1, 2))
        check(a['address'] == b['address'], 'fixed address')
        x = data['C5_'+channel]
        return np.array_equal(x[2*a['i']+a['side']], x[2*b['i']+b['side']])

    same = {k for k in keys if equal_features(k, 'RGB') and equal_features(k, 'depth')}
    far_keys = {(r['group'], r['side']) for r in hazardous}
    pairs = {k: paired(scores, matched, sample) for k, sample in
             [('all', keys), ('far', far_keys), ('equal_rgb_depth_features', same),
              ('far_equal', far_keys & same)]}
    misses = [dict(layout=r['group'], side=r['side'], length=r['length'],
                   hits=r['signals']['full'], old=r['signals']['old'],
                   predicted={m: int(np.argmax(rows[r['i'], r['side']]['scores'][m]))
                              for m in scores}) for r in sets['miss_tile']]
    return dict(subsets=subsets, pairs=pairs, missed=misses)


def main(folder):
    with (HERE/'runs.csv').open() as handle:
        jobs = {r['evidence']: r for r in csv.DictReader(handle) if r['exit'] == '0'}
    for name, r in jobs.items():
        check(load(folder, r, name).read_bytes() == (HERE/name).read_bytes(), name)
    a, b = (jobs[s+'_summary.json'] for s in ('dynamic', 'response'))
    dynamic = json.loads(load(folder, a, 'dynamic.json').read_bytes())['visible']
    predictions = json.loads(load(folder, b, 'response.json').read_bytes())['C5']
    with np.load(load(folder, b, 'response_inputs.npz'), allow_pickle=False) as archive:
        data = {k: archive[k] for k in ('C5_RGB', 'C5_depth')}
    result = cross(dynamic, predictions, data)
    print(json.dumps(result, sort_keys=True, allow_nan=False))


if __name__ == '__main__':
    main(Path(sys.argv[1]))

"""Trusted CPU audit of the eight preselected F1 pairs, no model or new labels."""
import json
import os
from pathlib import Path
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, os.environ['V7'])
from experiments.E4_66_admission.run import prepare, validate, require, digest, sha


def main(out, prep, old):
    import v11_fetch
    require(sha(prep/'private.json') == '3e8cc8769c31af37bff5c07b6bdd5dc2400e9909fc9294b4b0bb053ddec59bdf'
            and sha(prep/'panel.json') == '56f53e08c1b7f8569580e61ad5a4d2c4160ecf7205e910f31df0065c3d979375'
            and sha(old/'calls.jsonl') == '138b42dc41aa8f96ce264bc9ac49bca1f53edf9553e228fc0a0ffb633e1a9364'
            and sha(old/'reader.json') == '4b989b9846f96b00f12a63c394337dbe0ad8af092d9eccf3b624639abdba8ca4',
            'input changed')
    for file, pin in json.loads((old/'reader.json').read_bytes()).items():
        require(sha(Path(os.environ['B'])/file) == pin, 'reader drift')
    rows = {r['trial']: r for r in map(json.loads, (old/'calls.jsonl').read_text().splitlines())}
    require([r['trial'] for r in prepare()] == list(rows), 'scope')
    parents = defaultdict(list)
    for i, x in enumerate(json.loads((prep/'private.json').read_bytes())):
        if x['primary'].startswith('F1.'):
            parents[x['id']].append((i, rows[x['trial']]))
    require(len(parents) == 10, 'F1 selection')
    pairs = []
    for (i, a), (j, b) in parents.values():
        if any(a[k] != b[k] for k in ('rgb13', 'depth13')):
            continue
        require(all(a[k] == b[k] for k in ('split', 'query', 'motion', 'K')), 'matching')
        sides = []
        for row in (a, b):
            x = validate(v11_fetch.fetch(row['trial']), depth=True, bank=False)
            for key, name in [('rgb','rgb'), ('depth_m','depth'), ('K_rgb','K')]:
                require(digest(x[key]) == row[name], name)
            require(digest(x['camera_cv'], x['t_s']) == row['motion'] and
                    digest(*(x[k] for k in sorted(x) if k not in {'rgb','depth_m','valid'})) == row['query'],
                    'motion or command')
            sides.append(x)
        x, y = sides
        n = len(x['rgb'])
        require(n == len(y['rgb']) and n in (29, 45), 'length')
        diff = {}
        for k in ('rgb', 'depth_m', 'camera_cv', 't_s'):
            diff[k] = [t for t in range(n) if not np.array_equal(x[k][t], y[k][t])]
        require(not diff['camera_cv'] and not diff['t_s'] and diff['rgb'], 'trajectory')
        suffix = n - 1 - max(diff['rgb'] + diff['depth_m'])
        require(suffix >= 13, 'suffix')
        pairs.append(dict(indices=[i,j], split=a['split'], frames=n, diff=diff, suffix=suffix))
        print('aligned', a['split'], n, suffix, flush=True)
    pairs.sort(key=lambda p: p['split'] != 'train')
    require([p['split'] for p in pairs] == ['train']*4 + ['dev']*4, 'split')
    with (out/'pairs.json').open('x') as stream:
        json.dump(pairs, stream)


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))

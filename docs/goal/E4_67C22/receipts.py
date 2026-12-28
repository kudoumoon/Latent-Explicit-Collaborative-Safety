"""Verify private C22 receipts locally, then recount matched E2/E3 changes without training."""
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent


def check(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    sha = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(2**20), b''):
            sha.update(block)
    return sha.hexdigest()


def verify(directory):
    rows = csv.DictReader((ROOT / 'runs.csv').read_text().splitlines())
    paths = {}
    for row in rows:
        task = row['task']
        p = directory / row['run']
        check((p / 'commit').read_text().strip() == row['commit'], task)
        check((p / 'exit').read_text().strip() == row['exit'], task)
        for name, field in [('log', 'log'), ('packages', 'packages'), ('launch.sh', 'launch'),
                            ('inputs.sha256', 'manifest'), ('protocol.md', 'protocol'),
                            (row['evidence'], 'evidence')]:
            check(digest(p / name) == row[field + '_sha256'], (task, name))
        paths[task[4:]] = p
        if row['exit'] != '0':
            continue
        receipt = json.loads((p / 'done.json').read_bytes())
        receipt.update(receipt.get('weights', {}))
        check(receipt['summary'] == digest(ROOT / (task + '.json')), task)
        for item in [*p.glob('*.npz'), p / 'summary.json', *p.glob('private.json'), *p.glob('scores.json')]:
            key = {'private.json': 'details', 'scores.json': 'labels'}.get(item.name, item.stem)
            check(digest(item) == receipt[key], (task, item.name))
    arrays = list(paths['d2'].glob('*.npz'))
    check(len(arrays) == 6 and all(digest(f) == digest(paths['d1'] / f.name) for f in arrays), 'D1')
    return paths


def load(folder, name, prefix=''):
    with np.load(folder / (name + '.npz'), allow_pickle=False) as f:
        return {k[len(prefix):]: f[k] for k in f.files if k.startswith(prefix)}


def paired(paths):
    folder = paths['d3']
    start = load(folder, 'start')
    plan = load(folder, 'requests', 'near_two__')
    first = load(folder, 'initial', 'outward_near_two__')
    second = load(folder, 'followup', 'outward_near_renew__')
    replies = load(folder, 'decisions', 'outward_near_renew__')
    old, new = [load(paths[tag], 'decisions') for tag in ('e2', 'e3')]
    for tag in old:
        if tag.endswith('_16'):
            for state in (old, new):
                check(np.array_equal(state[tag], state['greedy_16']), tag)
    before, after = (state['greedy_16'][2] == 'PASS' for state in (old, new))
    check(not (before & ~after).any(), 'lost motion')
    groups = {}
    for z, r in enumerate(second['index']):
        i, side, j = plan['rows'][r]
        if start['grant'][i, side, j, -1] or replies['state'][i, side, j] != 'PASS':
            continue
        case = (j, start['axes'][i, side], start['grant'][i, side, j, -1],
                plan['columns'][r], plan['path'][r], plan['halt'][r], first['xyz'][r],
                second['columns'][z], replies['xyz'][z])
        key = tuple(np.asarray(a).tobytes() for a in case)
        groups.setdefault(key, []).append((bool(before[r]), bool(after[r])))
    check(all(len(set(rows)) == 1 for rows in groups.values()), 'within-key disagreement')
    raw = [v for rows in groups.values() for v in rows]
    unique = [v[0] for v in groups.values()]
    count = lambda a: (len(a), sum(x for x, _ in a), sum(y for _, y in a))
    check(count(raw) == (61, 48, 60) and count(unique) == (17, 15, 16), 'matched outcomes')
    print('Outward extensions (eligible, E2, E3), rows', count(raw), 'distinct verifier inputs', count(unique))


if __name__ == '__main__':
    paired(verify(Path(sys.argv[1])))
    print('Receipts, published summaries, preserved D1 arrays and E2/E3 paired checks OK.')

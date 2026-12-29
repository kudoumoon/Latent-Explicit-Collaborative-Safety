"""Check archived C4-A and C6 keys on V11 dev. No scoring or fitted models."""
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))
from experiments.E4_67C4A_audit.run import MIRRORS, check, read, sha


def archive(stage, topic, task, filename):
    docs = ROOT / 'docs' / 'goal' / ('E4_67' + stage)
    with (docs / 'runs.csv').open() as f:
        row, = [x for x in csv.DictReader(f) if x['task'] == task]
    run = ROOT / 'outputs' / ('E4_67' + stage + '_' + topic) / row['run']
    manifest = run / 'manifest.sha256'
    check(row['exit'] == '0' and sha(manifest) == row['manifest_sha256'], task)
    files = {name: digest for digest, name in
             (line.split(maxsplit=1) for line in manifest.read_text().splitlines())}
    check(sha(run / filename) == files[filename], filename)
    if row['evidence'] == 'summary.json':
        check(sha(run / 'summary.json') == row['evidence_sha256'] ==
              sha(docs / 'summary.json'), task + ' summary')
    else:
        check(row['evidence'] == filename and files[filename] == row['evidence_sha256'], task)
    return run, json.loads((run / filename).read_bytes())


def main():
    _, pairs = archive('A', 'paths', 'align1', 'pairs.json')
    geom, index = archive('C2', 'local', 's67c2geo3', 'index.json')
    _, plan = archive('C4A', 'audit', 's67c4aaudit1', 'dev.json')
    _, score = archive('C6', 'readout', 's67c6score1', 'private.json')
    dev = {i for i, x in index.items() if x['split'] == 'dev'}
    hist = {x['i']: x for x in score['history']}
    check(set(hist) == dev and len(dev) == len(score['history']) == 23, 'history IDs')
    check(len({x['group'] for x in hist.values()}) == 11, 'groups')
    actions = {(x['unit'], x['action']): x for x in plan['actions']}
    check(len(actions) == len(plan['actions']) == 23 * 34, 'candidate keys')
    for i, h in hist.items():
        y = read(geom, i + '.eval.npz', index[i]['evaluation'])
        check(h['labels'] == y['labels'].tolist() and len(h['labels']) == 34 and
              h['f1'] == int(y['f1']) and h['group'] == index[i]['group'], 'C6 labels')
        for j, label in enumerate(h['labels']):
            entry = actions[i, j]
            check(entry['group'] == h['group'] and
                  entry['label'] == ('STOP' if j == 1 else label) and
                  entry['supported'] == bool(y['count'][j].any()), 'C4-A labels')
        for name in ('joint', 'NPW', 'command', 'geometry', 'joint_mean'):
            x = h['logits'][name]
            check(len(x) == 34 and x[1] is None and np.isfinite(x[:1] + x[2:]).all(), name)

    mirrors = [x for x in plan['f1'] if x['kind'] == 'mirror']
    expected = set()
    for k, pair in enumerate(pairs):
        if pair['split'] != 'dev':
            continue
        i, j = [f'{u:03d}' for u in pair['indices']]
        check(hist[i]['f1'] == hist[j]['f1'] == k and pair['suffix'] >= 13 and
              hist[i]['group'] == hist[j]['group'], 'pair keys')
        u, v = [read(geom, t + '.npz', index[t]['sha']) for t in (i, j)]
        for key in ('poses', 'moves', 'K'):
            np.testing.assert_allclose(u[key], v[key], atol=1e-6, rtol=0, equal_nan=False)
        expected.update((k, hist[i]['group'], a, b) for a, b in MIRRORS)
    check(len(mirrors) == len(expected) == 56 and
          {(x['unit'], x['group'], x['a'], x['b']) for x in mirrors} == expected, 'mirror keys')
    kept = [x for x in mirrors if x['eligible']]
    check(len(kept) == 3 and len({x['group'] for x in kept}) == 2, 'C4-A scope')
    print('V11 dev aligned: 23 histories, 11 groups, 759 movements, 23 STOP')
    print('C4-A mirror keys: 56, eligible: 3 in 2 groups. No response estimates.')


if __name__ == '__main__':
    main()

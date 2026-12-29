"""Read numerical features and train-only supervision. Seal all dev scores first."""
import json
from pathlib import Path
import sys
import time

import numpy as np

from .design import predict
from .physical import verify_input
from .prepare import save, sha
from wms.safemove import require
from wms.smb import Development
from wms.smb_evaluation import references


def ledger(folders, source):
    items = {}
    for folder in folders:
        require((folder/'exit').read_text().strip() == '0', 'features exit')
        m = json.loads((folder/'done.json').read_bytes())
        require(m['source'] == source, 'feature identity')
        for i, pin in m['records'].items():
            path = folder/(i+'.npz')
            require(i not in items and sha(path) == pin, 'feature file')
            items[i] = path
    require(set(items) == {f'{i:03d}' for i in range(321)}, 'history set')
    return items


def load(files, exclude=()):
    rows = []
    for i in sorted(files):
        with np.load(files[i], allow_pickle=False) as x:
            rows.append({k: x[k] for k in x.files if k not in exclude})
    return {k: np.stack([r[k] for r in rows]) for k in rows[0]}


def supervise(data, prep, actions):
    labels = references(Development(data, split='train'), 'counterfactual')
    roster = json.loads((prep/'private.json').read_bytes())
    require(set(labels) == {roster[f'{i:03d}']['trial'] for i in range(231)}, 'training only')
    result = np.full((231, 34), -1, dtype=np.int8)
    for j in range(231):
        row = roster[f'{j:03d}']
        require(row['split'] == 'train' and sorted(row['order']) == list(range(34)), 'dispatch')
        for k, idx in enumerate(row['order']):
            require((idx == 1) == (np.linalg.norm(actions[j, k]) == 0), 'stop')
            r = labels[row['trial']][idx]
            if idx != 1 and r['static_safe'] and r['status'] in ('BLOCK', 'FREE'):
                result[j, k] = int(r['status'] == 'BLOCK')
    require(sum(a['status'] == 'BLOCK' and a['static_safe'] for t in labels.values()
                for a in t) == 481, 'training dynamic positives including STOP')
    return result


def main(data, prep, out, stage, folders):
    t = time.monotonic()
    info = verify_input(prep)
    n = 3 if stage == 'A' else 4
    require(len(folders) == n and stage in ('A', 'B'), 'feature inputs')
    geo = load(ledger(folders[:3], info['geo']), exclude=('sites',))
    if stage == 'B':
        bound = json.loads((folders[3]/'done.json').read_bytes())
        require(bound['geo'] == info['geo'] and
                bound['sites'] == [sha(p/'done.json') for p in folders[:3]], 'address mismatch')
    extra = {} if n == 3 else load(ledger(folders[3:], info['vision']))
    labels = supervise(data, prep, geo['actions'])
    scores, coef = {}, {}
    for name, results, beta in predict(geo, labels, stage, extra):
        require(not set(results) & set(scores), 'overlap')
        scores.update(results)
        if beta is not None:
            coef[name] = beta
        print('fit', name, round(time.monotonic()-t, 3), flush=True)
    for name, rows in [('scores', scores), ('weights', coef)]:
        with (out/(name+'.npz')).open('xb') as f:
            np.savez(f, **rows)
    require(all(v.shape == (90, 34) for v in scores.values()), 'development scores')
    save(out/'done.json', dict(scores=sha(out/'scores.npz'), weights=sha(out/'weights.npz'),
                               source=info, stage=stage, inputs=[sha(p/'done.json') for p in folders],
                               positive=int((labels == 1).sum()), negative=int((labels == 0).sum())))


if __name__ == '__main__':
    data, prep, out, stage, *dirs = sys.argv[1:]
    main(Path(data), Path(prep), Path(out), stage, list(map(Path, dirs)))

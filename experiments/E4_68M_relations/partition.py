"""M3. Grouped training-side partitions, defined without consulting case outcomes."""
import json
from pathlib import Path
import sys

import numpy as np
from experiments.E4_68F_relations.score import check, digest
from experiments.E4_68M_relations.expand import ORDER, TRAIN_ONLY, FAMILIES
from experiments.E4_52_history_binding.protocol import store

COLUMNS = ('group', 'asset', 'parent', 'component', 'family')


def assign(group):
    """Balance F3 first, then all histories. No hazard labels or feature quality."""
    c, family = group['component'], group['family']
    unique = np.unique(c)
    core = family == 3
    sizes = {j: (int((core & (c == j)).sum()), int((c == j).sum())) for j in unique}
    count = np.zeros((4, 2), dtype=int)
    fold = np.full(len(c), -1, dtype=int)
    for j in sorted(unique, key=lambda x: (-sizes[x][0], -sizes[x][1], x)):
        key = (lambda k: (*count[k], k)) if sizes[j][0] else (lambda k: (count[k, 1], k))
        k = min(range(4), key=key)
        fold[c == j] = k
        count[k] += sizes[j]
    for k in range(4):
        test = fold == k
        check((test & core).any() and (test & ~core).any(), 'empty split')
        for name in ('parent', 'asset', 'group', 'component'):
            v = group[name]
            check(not np.intersect1d(v[test], v[~test]).size, 'overlap '+name)
    check((fold >= 0).all(), 'unassigned')
    return fold


def design(group):
    fold = assign(group)
    c = group['component']
    f3 = group['family'] == 3
    linked = np.isin(c, c[f3])
    rows = []
    for k in range(4):
        train = fold != k
        # Evaluate the identical fold in every dose. No external or development rows.
        row = dict(core=train & f3, remote=train & (f3 | ~linked), all=train,
                   test_core=~train & f3, test_linked=~train & ~f3 & linked,
                   test_remote=~train & ~linked)
        check(not (row['core'] & ~row['remote']).any() and not (row['remote'] & ~train).any(),
              'non-nested cohort')
        rows.append(row)
    return fold, linked, rows


def main(out, data):
    pin = json.loads((data/'done.json').read_bytes())
    check(pin['order'] == ORDER and pin['train_only'] == TRAIN_ONLY and pin['split'] == 'train'
          and digest(data/'targets.npz') == pin['targets'], 'edition')
    with np.load(data/'targets.npz') as arrays:
        groups = {name: arrays[name] for name in COLUMNS}
    check(all(v.shape == (195,) for v in groups.values()) and
          all(int((groups['family'] == int(k[1])).sum()) == n for k, n in FAMILIES.items()),
          'eligible histories')
    fold, linked, rows = design(groups)
    check(np.array_equal(groups['family'] == 3, np.arange(195) < 39)
          and int(linked.sum()) == 91, 'core order or overlap')
    n = [{name: int(x.sum()) for name, x in row.items()} for row in rows]
    file = out/'partition.npz'
    with file.open('xb') as fp:
        np.savez(fp, fold=fold, linked=linked, **{k: np.stack([r[k] for r in rows]) for k in rows[0]})
    store(out/"done.json", dict(order_m=ORDER, prepared=digest(data/'done.json'), folds=n,
         files={file.name: digest(file)}, role='train-side connected components only'))


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))

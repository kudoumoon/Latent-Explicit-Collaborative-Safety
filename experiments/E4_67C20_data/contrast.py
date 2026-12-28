"""Count matched alternative actions using only the strict development bank."""
from collections import defaultdict
from itertools import combinations
from pathlib import Path
import io
import sys

import numpy as np

from experiments.E4_67C11_value.intake import dump
from wms import smb_diverse
from wms.safemove import require
from wms.smb_evaluation import references


def indicators(bank, statuses):
    require(bank.shape == (34, 3) and np.isfinite(bank).all()
            and np.linalg.norm(bank[1]) == 0 and np.linalg.norm(bank[0]) > 0, 'actions')
    x = bank[2:]
    require(np.all(np.linalg.norm(x, axis=1) > 0), 'alternative stop')
    require(all(len(row) == 34 for row in statuses), 'target shape')
    lengths = np.linalg.norm(x, axis=1)
    diff = np.linalg.norm(x[:, None]-x[None, :], axis=-1) >= .001
    same = diff & (np.abs(lengths[:, None]-lengths) <= 1e-6)
    labels = np.asarray(statuses)[:, 2:]
    require(np.isin(labels, ['FREE', 'BLOCK', 'CONTACT']).all(), 'target')
    free, block = labels == 'FREE', labels == 'BLOCK'

    def found(a, b, mask):
        return bool((a[:, None] & b[None, :] & mask).any())

    histories = [dict(equal_mixed=found(f, b, same), contact=bool(c.any()))
                 for f, b, c in zip(free, block, labels == 'CONTACT', strict=True)]
    pairs = []
    for i, j in combinations(range(len(labels)), 2):
        ab, ba = block[i] & free[j], free[i] & block[j]
        stable = (block[i] & block[j]) | (free[i] & free[j])
        pairs.append(dict(flip=bool((ab | ba).any()), stable_equal=found(ab | ba, stable, same),
                          stable_free=found(ab | ba, free[i] & free[j], same),
                          stable_block=found(ab | ba, block[i] & block[j], same),
                          reverse=found(ab, ba, diff), reverse_equal=found(ab, ba, same)))
    return dict(histories=histories, pairs=pairs, contacts=int((labels == 'CONTACT').sum()))


def summarize(groups):
    result = dict(groups=len(groups), scenes=len({s for s, _ in groups}),
                  contacts=sum(g['contacts'] for _, g in groups))
    for unit in ('histories', 'pairs'):
        result[unit] = sum(len(g[unit]) for _, g in groups)
        for metric in groups[0][1][unit][0]:
            rows = [(s, sum(int(r[metric]) for r in g[unit])) for s, g in groups]
            result[metric] = dict(n=sum(n for _, n in rows), groups=sum(n > 0 for _, n in rows),
                                  scenes=len({s for s, n in rows if n}))
    return result


def evaluate(root, split):
    routes = smb_diverse._routes(root, split)
    by_group = defaultdict(list)
    for row, pins in routes.values():
        if row['family'] != 'F4':
            by_group[row['group']].append((row, pins[1]))

    class Subset:
        def roster(self, name):
            require(name == 'diverse', 'scope')
            return [r for g in by_group.values() for r, _ in g]

    data = Subset()
    data.root, data.split = root, split
    expected = (61, 195) if split == 'train' else (21, 68)
    require((len(by_group), len(data.roster('diverse'))) == expected, 'strict split')
    ref = references(data, 'diverse')
    aggregate = defaultdict(list)
    raw = []
    for group, entries in by_group.items():
        (scene, family, (name, pin)), = {(r['scene'], r['family'], p) for r, p in entries}
        path = root/'dynamic'/name
        native = np.load(io.BytesIO(smb_diverse._verified(path, pin)), allow_pickle=False)
        order = smb_diverse._order(group)
        bank = native[order].astype(np.float64)
        y = [[z['status'] for z in ref[r['trial']]] for r, _ in entries]
        require(all(r['group'] == group and r['split'] == split for r, _ in entries)
                and all(z[1] == 'FREE' for z in y), 'group and STOP')
        v = indicators(bank, y)
        raw.append(dict(entries=entries, order=order, bank=bank.tolist(), statuses=y, counts=v))
        for k in ('all', family):
            aggregate[k].append((scene, v))
    return raw, {key: summarize(rows) for key, rows in aggregate.items()}


def run(out, root):
    raw, summary = {}, {}
    for split in ('train', 'dev'):
        raw[split], summary[split] = evaluate(root, split)
    dump(out/'done.json', dict(details=dump(out/'private.json', raw),
                               summary=dump(out/'summary.json', summary)))


if __name__ == '__main__':
    run(*map(Path, sys.argv[1:]))

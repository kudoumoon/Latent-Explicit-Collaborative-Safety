"""Two retained tiles after four paid rereads. All scoring is downstream of the policy."""
from collections import defaultdict
import csv
import hashlib
from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np

from .relook import annotations, check, METHODS

PAIRS = tuple(combinations(range(4), 2))


def select(predicted, projected, refuted):
    """Exact two-ticket maximum coverage on the public 34-action bank."""
    check(predicted.shape == projected.shape == refuted.shape == (4, 34), 'receipt table')

    def best(utility):
        return max(PAIRS, key=lambda pair: utility[list(pair)].max(axis=0).sum())

    feedback = np.concatenate([projected, refuted], axis=1)
    return dict(first=(0, 1), recent=(2, 3), relation=best(predicted),
                replies=best(feedback.astype(float)),
                joint=best(np.concatenate([projected * predicted, refuted * predicted], axis=1)))


def plans(reads, predictions):
    with np.load(predictions) as x:
        risk = x['risk'].copy()
        # Uncalibrated score for ordering, not a probability of passage.
        support = np.exp(-np.logaddexp(0., -x['point'].reshape(39, 34, -1).astype(float)))
    bank = defaultdict(list)
    with reads.open() as f:
        for row in csv.DictReader(f):
            method = row.pop('method')
            cells = {k: int(v) for k, v in row.items()}
            bank[method, cells['h']].append(cells)
    check(len(bank) == 39*len(METHODS), 'replay')
    saved = []
    for (name, h), rows in bank.items():
        check([(r['rank'], r['d']) for r in rows] ==
              [(i+1, j) for i in range(4) for j in range(34)], 'read ordering')
        patches = np.array([r['patch'] for r in rows]).reshape(4, 34)
        check((patches == patches[:, :1]).all() and len(set(patches[:, 0])) == 4, 'addresses')
        pt = patches[:, 0]
        proj = np.array([r['extra48'] > 0 for r in rows]).reshape(4, 34)
        refuted = np.array([r['36_48_passed']+r['42_48_passed'] > 0 for r in rows]).reshape(4, 34)
        kept = select(support[h][:, pt].T, proj, refuted)
        saved.append((name, h, pt, kept, risk[h] < .5,
                      np.array([r['trigger'] for r in rows[::34]]), proj, refuted))
    return saved


def score(saved, labels):
    y = labels['y']
    tables = annotations(labels)
    report = {}
    parent = {}
    for method, h, pt, kept, low, trigger, proj, refuted in saved:
        part = report.setdefault(method, defaultdict(int))
        group = parent.setdefault(method, {}).setdefault(str(h//3+1), defaultdict(int))
        for row in (part, group):
            row['purchased'] += 4
            row['low_block'] += int((low & y[h]).sum())
            row['high_block'] += int((~low & y[h]).sum())
            row['refuted_still_block'] += int((refuted.any(0) & y[h]).sum())
            row['refuted_still_block_low'] += int((refuted.any(0) & y[h] & low).sum())
            row['refuted_and_projected'] += int((refuted.any(0) & proj.any(0)).sum())
            for label in ('source', 'static', 'sync'):
                matrix = tables[label]['noncenter'][h][:, pt].T
                found = matrix.any(0) & y[h]
                row[label] += int(found.sum())
                row[label+'_low'] += int((found & low).sum())
                from_high = matrix[~low[trigger]].any(0)
                row[label+'_high_to_low'] += int((found & low & from_high).sum())
                row[label+'_reuse_only_low'] += int((found & low & ~(
                    matrix & (trigger[:, None] == np.arange(34))).any(0)).sum())
                row[label+'_lost_all_high_gate'] += int((found & low & ~from_high).sum())
                for k, pair in kept.items():
                    after = matrix[list(pair)].any(0) & found
                    row[label+'_'+k] += int(after.sum())
                    row[label+'_'+k+'_lost'] += int((found & ~after).sum())
    return dict(methods=report, groups=parent)


def main(pred, look, target, out):
    reads = look/'relook_reads.csv'
    hashes = json.loads((look/'done.json').read_text())['sha256']
    for f in (pred, reads, target):
        check(hashes[f.name] == hashlib.sha256(f.read_bytes()).hexdigest(), 'replay digest')
    saved = plans(reads, pred)
    with (out/'kept.csv').open('x', newline='') as f:
        w = csv.writer(f)
        w.writerow(['method', 'history', 'policy', 'address1', 'address2'])
        for name, h, pt, kept, *_ in saved:
            for k, ids in kept.items():
                w.writerow([name, h, k, *pt[list(ids)]])
    with np.load(target) as labels:
        result = score(saved, labels)
    result.update(inputs=hashes, kept=hashlib.sha256((out/'kept.csv').read_bytes()).hexdigest())
    with (out/'done.json').open('x') as f:
        json.dump(result, f, indent=2, sort_keys=True)


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))

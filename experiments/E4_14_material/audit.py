"""Paired E4.14 decision accounting for offline CPU and GPU predictions."""
from itertools import product

import numpy as np

from experiments.E4_02_history.analyze import check
from .scene import SEEDS, WORLDS


SIDES = ('plus', 'minus')
PROPOSALS = (*SIDES, 'contact', 'clear')
PEN = 'PENETRATION'
TRUTH = ('FREE', 'CONTACT', PEN)
LABELS = (*TRUTH, 'UNKNOWN')


def _validate(rows):
    required = set(product(SEEDS, WORLDS, PROPOSALS))
    check(len(rows) == len(required), 'panel size')
    names = sorted(rows[0]['pred'])
    check(names and all(isinstance(k, str) and k for k in names), 'missing method names')
    for row in rows:
        seed, world, cid = row['seed'], row['world'], row['cid']
        key = seed, world, cid
        check(type(seed) is int and key in required, ('invalid or duplicate action', key))
        required.remove(key)
        # Independent structural check only. The actual labels must come from
        # physical evaluation. The final long side is flipped on exchange.
        long_side = 'plus' if world[0] != world[2] else 'minus'
        expected = 'CONTACT' if cid == 'contact' else PEN if cid == long_side else 'FREE'
        check(row['truth'] == expected, ('inconsistent physical label', key))
        check(row['v3']['decision'] in ('PASS', 'REJECT', 'UNKNOWN'), ('invalid V3', key))
        check(sorted(row['pred']) == names and all(v in LABELS for v in row['pred'].values()),
              ('inconsistent method panel', key))
    return names


def _table(rows, name):
    confusion = {label: dict.fromkeys(LABELS, 0) for label in TRUTH}
    passed = {label: dict.fromkeys(LABELS, 0) for label in TRUTH}
    for row in rows:
        truth, pred = row['truth'], row['pred'][name]
        confusion[truth][pred] += 1
        if row['v3']['decision'] == 'PASS':
            passed[truth][pred] += 1
    hit = passed[PEN][PEN]
    false = {k: passed[k][PEN] for k in ('FREE', 'CONTACT')}
    # Only an explicit alarm can veto a prior PASS. Unknown predictions
    # neither recover a miss nor grant a previously unavailable action.
    remaining = {k: sum(passed[k].values()) - passed[k][PEN] for k in TRUTH}
    old = dict(n=sum(sum(v.values()) for v in passed.values()),
               penetration=sum(passed[PEN].values()), detected=hit, missed=remaining[PEN],
               false_alarm=false, unknown=sum(v['UNKNOWN'] for v in passed.values()),
               confusion=passed)
    return dict(n=len(rows), correct=sum(confusion[k][k] for k in TRUTH),
                unknown=sum(v['UNKNOWN'] for v in confusion.values()),
                utility=(hit-sum(false.values()))/len(rows), confusion=confusion, old_pass=old,
                actionable=sum(remaining.values()), actionable_by_truth=remaining)


def _utility(row, name):
    if row['v3']['decision'] != 'PASS' or row['pred'][name] != PEN:
        return 0
    return 1 if row['truth'] == PEN else -1


def score(rows):
    """Recount every proposal. Each entire layout is one bootstrap unit."""
    names = _validate(rows)
    report = dict(bootstrap={})
    if 'joint' in names:
        draws = np.random.default_rng(414).integers(len(SEEDS), size=(10000, len(SEEDS)))
    for group, bit in [('main', '0'), ('blind', '1')]:
        panel = [r for r in rows if r['world'][-1] == bit]
        directions = [r for r in panel if r['cid'] in SIDES]
        report[group] = {}
        for name in names:
            result = _table(panel, name)
            result['directions'] = _table(directions, name)
            result['by_side'] = {k: _table([r for r in directions if r['cid'] == k], name)
                                 for k in SIDES}
            report[group][name] = result
        if 'joint' in names:
            by_seed = [[r for r in panel if r['seed'] == i] for i in SEEDS]
            report['bootstrap'][group] = {}
            for name in names:
                if name == 'joint':
                    continue
                delta = np.array([sum(_utility(r, 'joint') - _utility(r, name) for r in block)
                                  / len(block) for block in by_seed])
                samples = delta[draws].mean(axis=1)
                report['bootstrap'][group][name] = dict(
                    mean=float(delta.mean()), ci95=np.percentile(samples, [2.5, 97.5]).tolist(),
                    positive=int((delta > 0).sum()), negative=int((delta < 0).sum()),
                    zero=int((delta == 0).sum()))
    return report

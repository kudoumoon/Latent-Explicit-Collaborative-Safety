"""I9. Mix simulated worlds by history before ranking. No score sharing between replicas."""
from collections import defaultdict
import json
from pathlib import Path
import sys
import numpy as np

from .decision import E, PINS, SEEDS, check, rows, key, plan, outcomes, digest, csv_write, KEY

WORLDS = ('inward', 'fixed', 'outward')
DRAWS = tuple(range(6804, 6834))


def assign(history, seed):
    rng = np.random.default_rng(seed)
    mapping = {}
    for family in range(3):
        ids = sorted({i for i in history if i//36 == family})
        for j, h in enumerate(rng.permutation(ids)):
            mapping[int(h)] = j % 3
    return mapping


def queues(raw, seed):
    mapping = assign([int(r['history']) for r in raw], seed)
    groups = defaultdict(list)
    for j, r in enumerate(raw):
        h = int(r['history'])
        panel = (WORLDS.index(r['scene'])-mapping[h]) % 3
        groups[h//36, panel].append(j)
    for ids in groups.values():
        check(len({(raw[j]['history'], raw[j]['scene']) for j in ids}) ==
              len({raw[j]['history'] for j in ids}), 'siblings mixed')
    return groups


def rank(raw, scores, seed):
    x = [(float(r['removed_fraction']), float(r['fresh_margin'])) for r in raw]
    schedule = defaultdict(dict)
    panels = queues(raw, seed)
    for ids in panels.values():
        pending = [j for j in ids if raw[j]['first'] == 'UNKNOWN']
        check(len(pending) >= 10, 'insufficient pending requests')
        for name, order in plan(pending, x, scores).items():
            check(set(order) == set(pending) and len(order) == len(pending), 'coverage')
            schedule[name].update({j: pos for pos, j in enumerate(order, 1)})
    check(len(panels) == 9 and all(len(v) == 435 for v in schedule.values()), 'queue accounting')
    return {name: sorted(j for j, rank in v.items() if rank <= 10)
            for name, v in schedule.items()}, panels


def evaluate(raw, selected, panels):
    truth = [r['truth'] for r in raw]
    out = {}
    rooms = []
    for ids in panels.values():
        changes = [raw[j]['full'] for j in ids if raw[j]['first'] == 'UNKNOWN']
        rooms.append([changes.count('REJECT'), changes.count('PASS')])
    for name, ids in selected.items():
        paid = set(ids)
        check(len(paid) == 90 and all(sum(j in paid for j in group) == 10
                                       for group in panels.values()), 'cost')
        decision = [r['full'] if j in paid else r['first'] for j, r in enumerate(raw)]
        s = outcomes(decision, truth)
        check(s['unsafe'] == s['free_reject'] == s['contact_reject'] == 0, 'physical error')
        out[name] = [s['reject']-132, s['free_pass'], s['pending'], s['pending_contact']]
    return dict(mixed=sum(min(r) > 0 for r in rooms), rooms=rooms,
                upper=sum(min(10, sum(r)) for r in rooms), result=out)


def main(out):
    names = list(PINS)
    raw = rows(E/names[0], PINS[names[0]])
    loc = {key(r): i for i, r in enumerate(raw)}
    check(len(raw) == len(loc) == 567, 'dispatch')
    p = {(loc[key(r)], r['model']): {n: float(v) for n, v in r.items()
                                     if n.startswith(('before_', 'after_'))}
         for r in rows(E/names[1], PINS[names[1]])}
    choices = [rank(raw, p, seed) for seed in DRAWS]
    with (out/'paid.json').open('x') as fp:
        json.dump([s for s, _ in choices], fp)
    sealed = digest(out/'paid.json')
    bank = {(key(r), r['mode']): r for r in rows(E/names[2], PINS[names[2]])
            if r['mode'] in ('near1', 'near32')}
    for r in raw:
        for n, k in [('near1', 'first'), ('near32', 'full')]:
            actual = bank[key(r), n]
            check(actual['truth'] == r['truth'] and actual['carry'] == r[k], 'physical response')
    draws = {seed: evaluate(raw, *choice) for seed, choice in zip(DRAWS, choices, strict=True)}
    schedule, panels = choices[0]
    ledger = []
    for name, ids in schedule.items():
        paid = set(ids)
        for room, js in sorted(panels.items()):
            for j in js:
                r = raw[j]
                ledger.append(dict(method=name, family=room[0], panel=room[1],
                                   **{k: r[k] for k in KEY}, paid=int(j in paid),
                                   truth=r['truth'], initial=r['first'],
                                   final=r['full'] if j in paid else r['first']))
    csv_write(out/'actions.csv', ledger)
    with (out/'done.json').open('x') as fp:
        json.dump(dict(scope='I4 physical replay with mixed queues. Repeated histories across draws.',
                       inputs=PINS, primary=DRAWS[0], models=SEEDS, columns=3357, cost=90,
                       receipts=sealed, actions=digest(out/'actions.csv'), draws=draws,
                       format=['new_reject', 'free_pass', 'pending', 'pending_contact']), fp, indent=2)


if __name__ == '__main__':
    main(Path(sys.argv[1]))

"""I4. Frozen, paid E-stream decision replay. No branch label in any ranking."""
from collections import Counter, defaultdict
from pathlib import Path
import json
import sys

from experiments.E4_68F_relations.relook import check, csv_write
from experiments.E4_68G_relations.feedback import digest
from experiments.E4_68H5_update.recount import rows

E = Path(__file__).resolve().parents[2] / 'docs/goal/E4_68E'
PINS = {
    'e68update1.requests.csv': 'd462034b374736cb4f011da8d0513e8b984ba89d0dcedcdad2a45c56e03e3543',
    'e68update1.response.csv': '3906d66ce329a0ebe9c42e5edd60f65f320e5a1487595bb43b79eeea3ccbd3c7',
    'e68live1.reviews.csv': '8dfe67abe848f82904289e746865d0a8cd4a144ffedbc7a0e8c5b697d85fcc24',
}
CAPS = (1, 4, 10, 20, 189)
KEY = ('scene', 'history', 'side', 'prefix')
SEEDS = (6801, 6802, 6803)


def key(r):
    return tuple(r[n] for n in KEY)


def alternate(first, second):
    """Serve two demand lists on alternate turns, skipping shared requests."""
    check(len(set(first)) == len(first) == len(second) and set(first) == set(second), 'queue')
    queues, used, result = [iter(first), iter(second)], set(), []
    for j in range(len(first)):
        k = next(x for x in queues[j % 2] if x not in used)
        used.add(k)
        result.append(k)
    return result


def plan(ids, x, p):
    """x contains receipt fields only. p contains existing OOF outputs."""
    def order(values):
        return sorted(ids, key=lambda i: -values[i])

    coverage = order({j: x[j][0] for j in ids})
    clearance = order({j: x[j][1] for j in ids})
    result = dict(removed=coverage, margin=clearance, physics_pair=alternate(clearance, coverage))
    for seed in SEEDS:
        for tag in ('signed', 'geometry', 'opposite'):
            model = tag + str(seed)
            for stage in ('before', 'after'):
                reject = order({j: p[j, model][stage+'_reject'] for j in ids})
                result[model+'_'+stage+'_pair'] = alternate(reject, coverage)
                if tag == 'signed' and stage == 'after':
                    result[model+'_reject'] = reject
                    for name, other in [('risk', 'danger_left'), ('decide', 'pass')]:
                        result[model+'_'+name] = order({
                            j: p[j, model]['after_reject'] + p[j, model]['after_'+other]
                            for j in ids})
    return result


def read_plans():
    names = list(PINS)
    raw = rows(E/names[0], PINS[names[0]])
    loc = {key(r): i for i, r in enumerate(raw)}
    check(len(loc) == len(raw) == 567, 'request key')
    p = {}
    for r in rows(E/names[1], PINS[names[1]]):
        k = loc[key(r)], r['model']
        check(k not in p, 'duplicate forecast')
        p[k] = {n: float(v) for n, v in r.items() if n.startswith(('before_', 'after_'))}
    groups = defaultdict(list)
    for i, r in enumerate(raw):
        if r['first'] == 'UNKNOWN':
            groups[r['scene'], int(r['history'])//36].append(i)
    check(len(groups) == 9 and sum(map(len, groups.values())) == 435, 'nine separate queues')
    x = [(float(r['removed_fraction']), float(r['fresh_margin'])) for r in raw]
    orders = defaultdict(dict)
    for ids in groups.values():
        for name, order in plan(ids, x, p).items():
            check(set(ids) == set(order) and len(order) == len(ids), 'request permutation')
            orders[name].update({j: rank for rank, j in enumerate(order, 1)})
    check(all(orders['removed'].get(i, 0) == int(r['removed']) for i, r in enumerate(raw)),
          'original ordering')
    return raw, orders


def outcomes(decisions, truth):
    pairs = Counter(zip(decisions, truth, strict=True))
    return dict(reject=pairs['REJECT', 'PENETRATION'], unsafe=pairs['PASS', 'PENETRATION'],
                free_pass=pairs['PASS', 'FREE'], contact_pass=pairs['PASS', 'CONTACT'],
                free_reject=pairs['REJECT', 'FREE'], contact_reject=pairs['REJECT', 'CONTACT'],
                pending_danger=pairs['UNKNOWN', 'PENETRATION'], pending_free=pairs['UNKNOWN', 'FREE'],
                pending_contact=pairs['UNKNOWN', 'CONTACT'], pending=decisions.count('UNKNOWN'))


def evaluate(raw, orders):
    name = list(PINS)[2]
    bank = {}
    for r in rows(E/name, PINS[name]):
        if r['mode'] in ('near1', 'near32'):
            k = key(r), r['mode']
            check(k not in bank, 'repeat receipt')
            bank[k] = r
    truth = [r['truth'] for r in raw]
    base = [r['first'] for r in raw]
    check(Counter(truth) == dict(PENETRATION=277, FREE=230, CONTACT=60), 'truth')
    for r in raw:
        for field, mode, cost in [('first', 'near1', 1), ('full', 'near32', 32)]:
            receipt = bank[key(r), mode]
            check(receipt['truth'] == r['truth'] and receipt['carry'] == r[field]
                  and receipt['carry'] in ('PASS', 'REJECT', 'UNKNOWN')
                  and int(receipt['cost']) == cost, 'judgement identity')
        check(r['first'] == 'UNKNOWN' or r['first'] == r['full'], 'lost earlier proof')
    ledger, totals = [], {}
    for method, ranks in orders.items():
        totals[method] = {}
        for cap in CAPS:
            paid = [ranks.get(i, cap+1) <= cap for i in range(len(raw))]
            choice = [bank[key(r), 'near32' if paid[i] else 'near1'] for i, r in enumerate(raw)]
            final = [c['carry'] for c in choice]
            fresh = [c['fresh'] for c in choice]
            check(all(not paid[i] or first == 'UNKNOWN' for i, first in enumerate(base)), 'overspend')
            summary = outcomes(final, truth)
            check(summary['unsafe'] == summary['free_reject'] == summary['contact_reject'] == 0,
                  'certificate contradiction')
            totals[method][cap] = dict(**summary, paid=sum(paid), columns=len(base)+31*sum(paid),
                                       new_reject=summary['reject']-132,
                                       fresh=outcomes(fresh, truth),
                                       by_world={world: dict(Counter(final[i] for i, r in enumerate(raw)
                                                                    if r['scene'] == world))
                                                 for world in sorted({r['scene'] for r in raw})})
            if cap == 10:
                ledger.extend(dict(**{k: r[k] for k in KEY}, method=method,
                                   rank=ranks.get(i, 0), truth=truth[i], paid=int(paid[i]),
                                   before=base[i], fresh=fresh[i], final=final[i])
                              for i, r in enumerate(raw))
    check(all(len({r[c]['paid'] for r in totals.values()}) == 1 for c in CAPS), 'unequal budgets')
    ref = totals['removed'][10]
    check((ref['paid'], ref['new_reject'], ref['free_pass']) == (90, 11, 35), 'E reproduction')
    return ledger, totals, outcomes(base, truth)


def main(out):
    raw, orders = read_plans()
    with (out/'orders.json').open('x') as fp:
        json.dump(orders, fp)
    plan_hash = digest(out/'orders.json')
    ledger, scores, first = evaluate(raw, orders)
    csv_write(out/'actions.csv', ledger)
    with (out/'done.json').open('x') as fp:
        json.dump(dict(scope='E controlled replay only, 189 commands in three sibling worlds',
                       inputs=PINS, seeds=SEEDS, caps=CAPS, primary=10, first=first, scores=scores,
                       plans=plan_hash, ledger=digest(out/'actions.csv')), fp, allow_nan=False, indent=2)


if __name__ == '__main__':
    main(Path(sys.argv[1]))

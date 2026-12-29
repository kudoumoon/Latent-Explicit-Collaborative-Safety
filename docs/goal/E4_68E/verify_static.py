"""Recalculate E1 from the seven adjacent public tables, using Python 3.10+.

Checks public decisions, charges, corrections and queue/site swaps. The nine
per-site predictions and raw depth arrays are private. Forecast checks cover
denominators and value ranges only. Only risk queue ranks can be reconstructed
from the single-request predictions.
"""
from collections import Counter, defaultdict
import csv
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parent
DANGER = 'PENETRATION'
CAPS = (1, 2, 4, 8, 12)
BUDGETS = (28, 56, 112, 336)
DIRECTIONS = [(i, s) for i in range(168) for s in range(2)]
KEYS = {(*d, j) for d in DIRECTIONS for j in range(3)}
MODELS = {arm + str(seed) for seed in (6801, 6802, 6803)
          for arm in ('mix', 'signed', 'unsigned', 'geometry', 'misaligned',
                      'noaux', 'relation', 'clearance', 'delta_old')}


def need(condition, context):
    if not condition:
        raise ValueError(context)


def check(record, context, **expected):
    for field, value in expected.items():
        got = record[field]
        if isinstance(value, float):
            need(math.isclose(float(got), value, rel_tol=1e-10, abs_tol=1e-12),
                 (context, field, got, value))
        else:
            need(got == value, (context, field, got, value))


def rows(name):
    with (ROOT / name).open(encoding='utf-8', newline='') as stream:
        yield from csv.DictReader(stream)


def grouped(name, column):
    groups = defaultdict(list)
    for row in rows(name):
        groups[row[column]].append(row)
    return groups


def direction(row):
    return int(row['history']), int(row['side'])


def witness(counts, base, key, tile, number):
    """A physical reply depends on history, side, length and paid address."""
    n = int(number)
    need(0 <= tile < 390 and 0 <= n <= 1024 and (not n or base[key][0] == DANGER),
         (key, tile, n))
    need(counts.setdefault((key, tile), n) == n, ('inconsistent reply', key, tile))
    return n > 0


def actions(report, counts):
    data = grouped('e68score2.actions.csv', 'model')
    need(set(data) == set(report) == MODELS, 'model roster')
    base, scores = {}, {}
    for model, records in data.items():
        summary = report[model]
        by_key = {(*direction(r), int(r['prefix'])): r for r in records}
        need(set(by_key) == KEYS and len(records) == len(KEYS), model)
        scores[model] = {}
        totals = Counter()
        for key, row in by_key.items():
            pair = row['truth'], row['base']
            need(base.setdefault(key, pair) == pair, (model, key, 'V3'))
            p, tile = float(row['risk']), int(row['tile'])
            need(0 <= p <= 1 and row['source'] in ('0', '1'), (model, key))
            scores[model][key] = p, tile
            hit = witness(counts, base, key, tile, row['count_if_paid'])
            totals['first'] += hit
            alarm, source = p >= .5, row['source'] == '1'
            gates = dict(alarm=alarm, evidence=source, union=alarm or source,
                         independent=alarm and not source)
            for gate, buy in gates.items():
                if buy and pair[1] == 'PASS':
                    totals[gate, 'calls'] += 1
                    totals[gate, 'fixed'] += hit
        check(summary, model, first=totals['first'])
        for gate in gates:
            check(summary[gate], (model, gate), calls=totals[gate, 'calls'],
                  fixed=totals[gate, 'fixed'])
        for field in ('risk', 'reverse'):
            if field not in summary:
                need(all(not r[field] for r in records), (model, field))
                continue
            ps = {k: float(r[field]) for k, r in by_key.items()}
            need(all(0 <= p <= 1 for p in ps.values()), (model, field))
            misses = [k for k, p in ps.items() if p < .5 and base[k][0] == DANGER]
            loss = math.fsum((p - (base[k][0] == DANGER))**2 for k, p in ps.items())
            check(summary[field], (model, field), brier=loss / len(ps), missed=len(misses),
                  weak_missed=sum(base[k][1] == 'PASS' for k in misses))
            if field == 'reverse':
                changes = sum((p >= .5) != (scores[model][k][0] >= .5) for k, p in ps.items())
                check(summary, model, changes=changes)
    need(Counter(base.values()) == {(DANGER, 'PASS'): 28, (DANGER, 'REJECT'): 368,
                                    ('FREE', 'PASS'): 568, ('CONTACT', 'PASS'): 44}, 'V3')
    return base, scores


def has_forecast(model):
    return model[:-4] in ('mix', 'signed', 'unsigned', 'geometry', 'misaligned')


def forecasts(base):
    expected = {(m, mode, scope, j) for m in MODELS for mode in ('factor', 'learned')
                if mode == 'factor' or has_forecast(m)
                for scope in ('all', 'V3_pass') for j in (1, 2)}
    for row in rows('e68score2.forecast.csv'):
        mode, scope, j = row['mode'], row['scope'], int(row['prefix'])
        key = row['model'], mode, scope, j
        expected.remove(key)
        selected = [y for k, (y, b) in base.items() if k[2] == j and (scope == 'all' or b == 'PASS')]
        hits, residual = int(row['hits']), int(row['residual'])
        need(int(row['n']) == 9 * len(selected) and hits >= 0 and residual >= 0
             and hits + residual == 9 * selected.count(DANGER), key)
        need(0 <= float(row['hit_mse']) <= 1 and 0 <= float(row['residual_mse']) <= 1, key)
        if mode == 'factor':
            need(not row['credit_mse'] and 0 <= float(row['mass_mae']) < 1e-12, key)
        else:
            need(0 <= float(row['credit_mse']) <= 1 and 0 <= float(row['mass_mae']) <= 2, key)
    need(not expected, expected)


def risk_order(scores, base, joint):
    families = defaultdict(list)
    for d in DIRECTIONS:
        proposals = defaultdict(list)
        for j in (1, 2):
            p, tile = scores[(*d, j)]
            if base[(*d, j)][1] == 'PASS':
                proposals[tile].append((p, j))
        if proposals:
            values = {t: (sum if joint else max)(p for p, _ in pairs)
                      for t, pairs in proposals.items()}
            tile = max(values, key=values.get)
            trigger = max(proposals[tile], key=lambda x: x[0])[1]
            families[d[0] // 28].append((values[tile], d, tile, trigger))
    return {d: (rank, v, tile, trigger) for family in families.values()
            for rank, (v, d, tile, trigger) in enumerate(sorted(family, key=lambda x: -x[0]), 1)}


def shared(report, scores, base, counts):
    data = grouped('e68score2.shared.csv', 'arm')
    expected = {f'{m}_{signal}_{policy}' for m in MODELS
                for signal in ('risk', 'peak', 'pq', 'hit', 'credit')
                if signal not in ('hit', 'credit') or has_forecast(m)
                for policy in ('solo', 'reuse', 'sum')}
    need(set(data) == set(report) == expected, 'shared roster')
    for name, records in data.items():
        model, signal, policy = name.rsplit('_', 2)
        if signal == 'risk':
            order = risk_order(scores[model], base, policy == 'sum')
        ranks, fixes = {}, []
        for r in records:
            d, f, rank = direction(r), int(r['family']), int(r['rank'])
            tile, trigger, priority = int(r['tile']), int(r['trigger']), float(r['priority'])
            need(d not in ranks and f == d[0] // 28 and trigger in (1, 2)
                 and base[(*d, trigger)][1] == 'PASS' and 0 <= priority <= 2, (name, d))
            ranks[d] = (f, rank, priority)
            if signal == 'risk':
                k, p, t, j = order[d]
                need((rank, tile, trigger) == (k, t, j) and math.isclose(priority, p), (name, d))
            for j, suffix in ((1, '06'), (2, '08')):
                key = (*d, j)
                hit = witness(counts, base, key, tile, r['count' + suffix])
                eligible, low = base[key][1] == 'PASS', scores[model][key][0] < .5
                fixed = eligible and hit and (j == trigger or policy != 'solo')
                for field, value in [('allow', eligible), ('low', low), ('fix', fixed)]:
                    need(int(r[field + suffix]) == value, (name, key, field))
                if fixed:
                    fixes.append((rank, f, low, j != trigger))
        need(len(records) == 72, name)
        for family in range(6):
            ranked = sorted((k, p) for f, k, p in ranks.values() if f == family)
            need([k for k, _ in ranked] == list(range(1, 13)) and
                 all(a[1] >= b[1] for a, b in zip(ranked, ranked[1:])), (name, family))
        for cap in CAPS:
            hits = [x for x in fixes if x[0] <= cap]
            by_family = Counter(x[1] for x in hits)
            check(report[name][str(cap)], (name, cap), calls=6*cap, fixed=len(hits),
                  fixed_low=sum(x[2] for x in hits), transfer=sum(x[3] for x in hits),
                  remaining=28-len(hits), family=[by_family[f] for f in range(6)])


def memory(report, base, counts):
    data = grouped('e68memory1.memory_requests.csv', 'arm')
    need(set(data) == set(report['policies']) and len(data) == 111, 'memory roster')
    orders, benefit, seen = {}, {}, set()
    for arm, records in data.items():
        ordered = sorted(records, key=lambda r: int(r['rank']))
        need([int(r['rank']) for r in ordered] == list(range(1, 337)) and
             {direction(r) for r in ordered} == set(DIRECTIONS), arm)
        priority = [float(r['priority']) for r in ordered]
        need(all(math.isfinite(p) for p in priority) and priority == sorted(priority, reverse=True), arm)
        orders[arm] = ({direction(r): i for i, r in enumerate(ordered)}, priority)
        benefit[arm] = {}
        tally, families = Counter(), Counter()
        for rank, r in enumerate(ordered, 1):
            d, tile = direction(r), int(r['tile'])
            seen.add((d, tile))
            fixed = []
            for j, suffix in enumerate(('04', '06', '08')):
                k = (*d, j)
                y, before = base[k]
                need((r['truth_' + suffix], r['base_' + suffix]) == (y, before), (arm, k))
                hit = witness(counts, base, k, tile, r['paid_' + suffix])
                after, removed = r['after_' + suffix], r['removed_' + suffix]
                if after != before:
                    need(j and y == DANGER and before == 'PASS' and after == 'REJECT'
                         and hit and removed in ('PASS', 'UNKNOWN')
                         and r['entry_write'] == r['incremental_write'] == '1', (arm, k))
                    fixed.append(j)
                    tally[j] += 1
                    families[d[0] // 28] += 1
                    tally[removed] += 1
            if fixed:
                benefit[arm][d] = fixed
            for key in ('incremental_write', 'entry_write', 'blocked'):
                tally[key] += int(r[key])
            if rank in BUDGETS:
                score = report['policies'][arm][str(rank)]
                total = tally[1] + tally[2]
                check(score, (arm, rank), calls=rank, pixels=1024*rank, fixed=total,
                      fixed_by_length=[tally[1], tally[2]], fixed_directions=len(benefit[arm]),
                      fixed_by_family=[families[i] for i in range(6)], normal_lost=0,
                      writes=tally['entry_write'], incremental_writes=tally['incremental_write'],
                      blocked=tally['blocked'], removed_to_pass=tally['PASS'],
                      removed_to_unknown=tally['UNKNOWN'])
                check(score['all_actions'], (arm, rank), normal_pass=612, normal_reject=0,
                      fixed=total, unsafe_pass=28-total, unknown=0)
    check(report['costs'], 'audited addresses', unique_audit_tiles=len(seen))
    return orders, benefit


def crossed(orders, benefit):
    """Count only directions with a correction. Zero-gain ties still take slots."""
    pending = {(q, s, c) for q in orders for s in benefit for c in BUDGETS}
    for r in rows('e68memory1.memory_cross.csv'):
        q, s, cap = key = r['queue'], r['site'], int(r['cap'])
        pending.remove(key)
        index, priorities = orders[q]
        cut = priorities[cap - 1]
        start = priorities.index(cut)
        n, k = priorities.count(cut), cap - start
        fixed, tied, above = Counter(), [], 0
        for d, gains in benefit[s].items():
            i = index[d]
            if i < cap:
                fixed.update(gains)
                fixed['directions'] += 1
            if i < start:
                above += len(gains)
            elif priorities[i] == cut:
                tied.append(len(gains))
        tied = sorted(tied + [0] * (n - len(tied)))
        expected = dict(fixed_06=fixed[1], fixed_08=fixed[2], fixed_directions=fixed['directions'],
                        normal_lost=0, tie_n=n, tie_k=k, tie_low=above+sum(tied[:k]),
                        tie_high=above+sum(tied[-k:]))
        check({f: int(r[f]) for f in expected}, key, **expected)
        check(r, key, tie_expected=above + k*sum(tied)/n)
    need(not pending, 'missing queue/site combinations')


def main():
    summary = json.loads((ROOT / 'e68score2.json').read_bytes())
    writes = json.loads((ROOT / 'e68memory1.json').read_bytes())
    need(summary['caps'] == list(CAPS), 'budgets')
    counts = {}
    base, scores = actions(summary['models'], counts)
    forecasts(base)
    shared(summary['queues'], scores, base, counts)
    orders, benefit = memory(writes, base, counts)
    crossed(orders, benefit)
    print(f'E1 verified {len(scores)*len(base)} actions, {len(summary["queues"])*72} shared reads, '
          f'{len(orders)*336} writeback requests, {len(orders)**2*len(BUDGETS)} queue/site comparisons.')


if __name__ == '__main__':
    main()

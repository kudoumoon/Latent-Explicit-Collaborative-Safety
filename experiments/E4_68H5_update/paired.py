"""Offline paired counts for one protocol, split and budget at a time."""
from collections import defaultdict
from collections.abc import Mapping


KEY = ('group', 'history', 'action')
TRUTH = ('PENETRATION', 'FREE', 'CONTACT')
STATES = {'alert': ('ALERT', 'QUIET'), 'decision': ('REJECT', 'PASS', 'UNKNOWN')}


def _count(x):
    return type(x) is int and x >= 0


def _index(rows, fields):
    result = {}
    required = set(KEY) | set(fields)
    allowed = required | ({'static_safe'} if 'status' in fields else set())
    for row in rows:
        if not isinstance(row, Mapping) or not required <= row.keys() <= allowed:
            raise ValueError('unexpected or missing record fields')
        key = tuple(row[k] for k in KEY)
        if not all(_count(k) or (type(k) is str and k.strip()) for k in key[:2]):
            raise ValueError('invalid group or history')
        if not _count(key[2]) or key in result:
            raise ValueError('invalid or duplicate action key')
        result[key] = row
    return result


def _truth(row):
    status = row['status']
    gate = row.get('static_safe', True)
    if type(gate) is not bool or status not in (*TRUTH, 'BLOCK'):
        raise ValueError('invalid physical reference')
    if not gate:
        if status != 'BLOCK':
            raise ValueError('invalid navigation gate')
        return 'NAVIGATION'
    return 'PENETRATION' if status == 'BLOCK' else status


def _state(row, stage):
    value = row[stage]
    if stage == 'alert':
        if type(value) is not bool:
            raise ValueError('a predeclared boolean alert is required')
        return 'ALERT' if value else 'QUIET'
    if value not in STATES['decision']:
        raise ValueError('invalid decision')
    return value


def _summary(keys, truth, predictions, stage, scope, budget, exact):
    states = STATES[stage]
    transitions = {t: {a: dict.fromkeys(states, 0) for a in states} for t in TRUTH}
    costs = {}
    for key in keys:
        rows = [p[key] for p in predictions]
        pair = tuple(r['cost'] for r in rows)
        if not all(_count(c) and c <= budget and (not exact or c == budget) for c in pair):
            raise ValueError('budget violation')
        request = key[:2] if scope == 'history' else key
        if costs.setdefault(request, pair) != pair:
            raise ValueError('inconsistent shared history cost')
        a, b = (_state(r, stage) for r in rows)
        if truth[key] != 'NAVIGATION':
            transitions[truth[key]][a][b] += 1

    by_truth = {}
    for t, table in transitions.items():
        right, wrong = states[:2] if t == 'PENETRATION' else states[1::-1]
        before = {a: sum(row.values()) for a, row in table.items()}
        after = {b: sum(row[b] for row in table.values()) for b in states}
        by_truth[t] = dict(n=sum(before.values()), baseline=before, candidate=after,
                           transitions=table, fixed=table[wrong][right],
                           introduced=table[right][wrong])
        if stage == 'decision':
            by_truth[t].update(error_to_unknown=table[wrong]['UNKNOWN'],
                               correct_to_unknown=table[right]['UNKNOWN'],
                               unknown_to_error=table['UNKNOWN'][wrong],
                               unknown_to_correct=table['UNKNOWN'][right])

    n = sum(row['n'] for row in by_truth.values())
    result = dict(requested=len(keys), navigation=len(keys)-n, scored=n,
                  legal=by_truth['FREE']['n']+by_truth['CONTACT']['n'],
                  cost_units=len(costs), by_truth=by_truth,
                  fixed=sum(row['fixed'] for row in by_truth.values()),
                  introduced=sum(row['introduced'] for row in by_truth.values()))
    for i, arm in enumerate(('baseline', 'candidate')):
        danger, free, contact = (by_truth[t][arm] for t in TRUTH)
        counts = dict(cost=sum(c[i] for c in costs.values()))
        if stage == 'alert':
            counts.update(missed_alerts=danger['QUIET'], free_false_alerts=free['ALERT'],
                          contact_false_alerts=contact['ALERT'])
        else:
            unknown = sum(by_truth[t][arm]['UNKNOWN'] for t in TRUTH)
            counts.update(unsafe_passes=danger['PASS'], free_rejects=free['REJECT'],
                          contact_rejects=contact['REJECT'],
                          legal_passes=free['PASS']+contact['PASS'],
                          unknown=unknown, decided=n-unknown)
        result[arm] = counts
    return result


def score(references, baseline, candidate, *, stage, budget, unit, scope='history', exact=False):
    """Join three complete record streams by (group, history, action).

    The trusted evaluator supplies the independent census. Map each ordered
    smb_evaluation reference to status and, for CF, static_safe. Navigation
    failures stay in the census and cost totals, outside physical denominators.
    Each prediction has just the key, integer cost and one field: alert (bool)
    or decision (PASS/REJECT/UNKNOWN). Convert array scalars to Python first.

    Repeat shared costs on all actions of a history. For independent queries
    use scope='action'. Both arms face the same cap in the declared unit.
    exact=True requires both to spend it in full. Fixed and introduced count
    direct wrong-to-right and right-to-wrong transitions. UNKNOWN shifts are
    separate. The caller verifies input provenance, receipts and physical proofs.
    Execution has no measurement in this offline interface.
    """
    if stage not in STATES or scope not in ('history', 'action'):
        raise ValueError('unsupported stage or budget scope')
    if not _count(budget) or type(exact) is not bool or not isinstance(unit, str) or not unit.strip():
        raise ValueError('invalid budget contract')
    refs = _index(references, ('status',))
    predictions = [_index(rows, (stage, 'cost')) for rows in (baseline, candidate)]
    if not refs or any(p.keys() != refs.keys() for p in predictions):
        raise ValueError('incomplete or unmatched census')
    truth = {k: _truth(row) for k, row in refs.items()}
    groups = defaultdict(list)
    for key in refs:
        groups[key[0]].append(key)

    def summarize(keys):
        return _summary(keys, truth, predictions, stage, scope, budget, exact)

    report = dict(alert=None, decision=None, execution=None,
                  budget=dict(limit=budget, unit=unit, scope=scope, exact=exact))
    report[stage] = dict(overall=summarize(refs),
                         groups=[dict(group=g, **summarize(keys)) for g, keys in groups.items()])
    return report

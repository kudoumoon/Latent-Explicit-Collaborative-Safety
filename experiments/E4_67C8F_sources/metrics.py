"""Paired retrieval accounting on the same candidate panel before any decision."""
from collections import Counter, defaultdict
from statistics import fmean


def _groups(values):
    by_group = defaultdict(list)
    for group, value in values:
        by_group[group].append(int(value))
    means = [fmean(v) for v in by_group.values()]
    return means


def _compare(rows, name, ref):
    pairs = [(r['g'], int(r['methods'][name]['hit']), int(r['methods'][ref]['hit']))
             for r in rows]
    diffs = _groups((g, a-b) for g, a, b in pairs)
    leave = None
    if len(diffs) > 1:
        loo = [fmean(diffs[:i]+diffs[i+1:]) for i in range(len(diffs))]
        leave = [min(loo), max(loo)]
    return dict(n=len(pairs), hit=sum(a for _, a, _ in pairs), ref=sum(b for _, _, b in pairs),
                gain=sum(a > b for _, a, b in pairs), loss=sum(a < b for _, a, b in pairs),
                groups=len(diffs), delta=fmean(diffs) if diffs else None, leave=leave)


def _paired(rows, name, ref, budget):
    full = [r for r in rows if len(r['methods'][name]['ids']) == budget
            and len(r['methods'][ref]['ids']) == budget]
    return dict(_compare(rows, name, ref), full=_compare(full, name, ref))


def _stratum(rows, name):
    """A missed nomination is a retrieval failure, never a measured feedback negative."""
    items = [r['methods'][name] for r in rows]
    values = {k: sum(int(v[k]) for v in items) for k in ('hit', 'first', 'any', 'tie', 'positive')}
    gain = sum(int(v['hit'] and not v['first']) for v in items)
    alarm = sum(int(r['alarm']) for r in rows)
    both = sum(int(r['alarm'] and r['methods'][name]['hit']) for r in rows)
    selected = [v for v in items if v['pick'] != -1]
    tp = sum(int(v['hit'] and v['positive']) for v in selected)
    fp = values['positive']-tp
    fn = values['hit']-tp
    means = _groups((r['g'], r['methods'][name]['hit']) for r in rows)
    return dict(**values, n=len(rows), groups=len(means), macro=fmean(means) if means else None,
                gain=gain, loss=values['first']+gain-values['hit'], both=both,
                only_alarm=alarm-both, only_hit=values['hit']-both,
                neither=len(rows)-alarm-values['hit']+both,
                tp=tp, fp=fp, fn=fn, tn=len(selected)-tp-fp-fn, unknown=len(rows)-len(selected))


def _costs(rows, name, budget):
    sizes = Counter()
    summaries, detailed = set(), set()
    for row in rows:
        obs = row['methods'][name]
        ids, pick = obs['ids'], obs['pick']
        if len(ids) > budget or len(set(ids)) != len(ids) or any(i < 0 for i in ids):
            raise ValueError('invalid nomination budget or repeated address')
        if pick == -1:
            if obs['hit'] or obs['positive']:
                raise ValueError('no selected block for measured feedback')
        elif pick not in ids:
            raise ValueError('unregistered detailed address')
        else:
            detailed.add((row['i'], pick))
        if (obs['first'] or obs['hit']) and not obs['any']:
            raise ValueError('hit outside pool support')
        if not ids and obs['any']:
            raise ValueError('empty pool with evidence')
        sizes[len(ids)] += 1
        summaries.update((row['i'], j) for j in ids)
    return dict(sizes=[sizes[j] for j in range(budget+1)],
                reads=sum(k*n for k, n in sizes.items()), unique=len(summaries),
                selected=sum(int(r['methods'][name]['pick'] != -1) for r in rows),
                unique_selected=len(detailed))


def panel(rows, budget):
    """Per-method public totals. Pair differences are method minus reference on BLOCK."""
    if budget < 1 or not rows or len({(r['i'], r['a']) for r in rows}) != len(rows):
        raise ValueError('invalid panel or repeated command')
    methods = rows[0]['methods']
    if not methods or any(r['methods'].keys() != methods.keys() or
                          r['label'] not in ('BLOCK', 'FREE', 'CONTACT') for r in rows):
        raise ValueError('unpaired methods or invalid labels')
    block = [r for r in rows if r['label'] == 'BLOCK']
    sets = dict(all=rows, block=block,
                silent=[r for r in block if not r['alarm']],
                supported=[r for r in block if r['supported']],
                missing=[r for r in block if not r['supported']],
                command=[r for r in block if r['a'] == 0],
                free=[r for r in rows if r['label'] == 'FREE'],
                contact=[r for r in rows if r['label'] == 'CONTACT'])
    extra = {'joint': ('no_h', 'shift', 'cover'), 'C2_CG': ('C2_G', 'C2_R', 'C2_V')}
    result = {}
    for name in methods:
        cost = _costs(rows, name, budget)
        refs = ('joint', 'geom') + extra.get(name, ())
        paired = {k: _paired(block, name, k, budget) for k in refs if k in methods}
        strata = {k: _stratum(subset, name) for k, subset in sets.items()}
        result[name] = dict(costs=cost, versus=paired, **strata)
    return result

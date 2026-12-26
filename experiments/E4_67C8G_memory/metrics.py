"""Anonymous G1–G4 counts. All risk scores are logits. Empty queries remain unscored."""
from collections import Counter, defaultdict
from math import exp, isfinite
from statistics import fmean

METHODS = ('recent', 'near', 'diverse', 'geo', 'joint', 'shift', 'full')
LABELS = ('BLOCK', 'FREE', 'CONTACT')
STAGES = ('kept', 'live', 'pool', 'hit')


def _validate(rows):
    seen = {}
    for r in rows:
        k = r['i'], r['a']
        if k in seen or r['a'] not in range(34) or r['a'] == 1 or r['label'] not in LABELS:
            raise ValueError('duplicated or invalid action')
        seen[k] = r
        if (set(r['methods']) != set(METHODS) or r['slots'] not in (3, 7)
                or not 0 <= r['early'] <= min(1170, r['n'])
                or r['n']-r['early'] > (r['slots']-3)*390):
            raise ValueError('invalid evidence support or unpaired methods')
        for m, x in r['methods'].items():
            missing = x['logit'] is None
            if (not 0 <= int(x['hit']) <= x['pool'] <= x['live'] <= x['kept'] <= r['n']
                    or not x['pool'] <= x['reads'] <= 2
                    or not 0 <= int(x['first']) <= x['pool']
                    or x['pool'] == x['reads'] > 0 and not x['first']
                    or m == 'full' and x['kept'] != r['n']
                    or (x['reads'] == 0) != missing or (x['fixed'] is None) != missing
                    or missing and x['live']
                    or not missing and (not isfinite(x['logit']) or not isfinite(x['fixed'])
                                        or x['fixed'] > x['logit'] + 1e-10)):
                raise ValueError('invalid retrieval funnel or risk coverage')
    return seen


def _mean(values):
    return fmean(values) if values else None


def _means(items):
    groups = defaultdict(list)
    for g, v in items:
        groups[g].append(v)
    return [fmean(groups[g]) for g in sorted(groups)]


def _metric(r, m, key):
    x = r['methods'][m]
    return float(x['kept']/r['n']) if key == 'mass' else int(x[key] > 0)


def _counts(rows, m):
    # mass is one vote per supported action spread evenly among its evidence addresses.
    supported = [r for r in rows if r['n']]
    values = {k: sum(_metric(r, m, k) for r in rows) for k in (*STAGES, 'first')}
    first_lost = [r for r in rows if r['methods'][m]['first'] and not r['methods'][m]['hit']]
    values.update(first_lost=len(first_lost),
                  gained_at_review=values['hit']+len(first_lost)-values['first'])
    mass = [_metric(r, m, 'mass') for r in supported]
    for k in ('kept', 'hit', 'mass'):
        subset = supported if k == 'mass' else rows
        values['macro_'+k] = _mean(_means((r['g'], _metric(r, m, k)) for r in subset))
    return dict(n=len(rows), supported=len(supported), groups=len({r['g'] for r in rows}),
                source_blocks=sum(int(r['n']) for r in rows),
                kept_blocks=sum(int(r['methods'][m]['kept']) for r in rows),
                mass=_mean(mass), **values)


def _compare(rows, m, ref, key):
    pairs = [(r['g'], _metric(r, m, key), _metric(r, ref, key)) for r in rows
             if key != 'mass' or r['n']]
    d = _means((g, x-y) for g, x, y in pairs)
    leave = [fmean(d[:i]+d[i+1:]) for i in range(len(d))] if len(d) > 1 else []
    return dict(n=len(pairs), groups=len(d), gain=sum(x > y for _, x, y in pairs),
                loss=sum(x < y for _, x, y in pairs), up=sum(x > 0 for x in d),
                down=sum(x < 0 for x in d), delta=_mean(d),
                leave=[min(leave), max(leave)] if leave else None)


def _losses(rows, m):
    lost = [r for r in rows if r['methods']['full']['hit'] and not r['methods'][m]['hit']]
    causes = Counter(next(k for k in STAGES if not r['methods'][m][k]) for r in lost)
    return dict(**_compare(rows, m, 'full', 'hit'), causes={k: causes[k] for k in STAGES},
                early_only=sum(int(r['n'] == r['early']) for r in lost),
                single=sum(int(r['n'] == 1) for r in lost),
                first_lost=sum(bool(r['methods']['full']['first']) and not r['methods'][m]['first']
                               for r in rows))


def _risk(rows, m, field):
    labels = {}
    errors = []
    for label in LABELS:
        group = [r for r in rows if r['label'] == label]
        z = [(r['g'], float(r['methods'][m][field])) for r in group
             if r['methods'][m][field] is not None]
        alarms = sum(a >= 0 for _, a in z)
        labels[label] = dict(n=len(group), missing=len(group)-len(z),
                             alarm=alarms, quiet=len(z)-alarms)
        for g, a in z:
            e = exp(-abs(a))
            p = (1 if a >= 0 else e)/(1+e)
            errors.append((g, (p-(label == 'BLOCK'))**2))
    d = _means(errors)
    return dict(n=len(rows), readable=len(errors), groups=len(d), macro_brier=_mean(d),
                brier=_mean([v for _, v in errors]), **labels)


def _mirrors(seen):
    for (i, a), r in seen.items():
        if 6 <= a < 20:
            other = seen[i, a+14]
            if {r['label'], other['label']} == {'BLOCK', 'FREE'}:
                yield (r, other) if r['label'] == 'BLOCK' else (other, r)


def _rank(pairs, m, field):
    wins = []
    for block, free in pairs:
        a, b = (r['methods'][m][field] for r in (block, free))
        if a is not None and b is not None:
            wins.append((block['g'], float(a > b)+.5*(a == b)))
    return dict(n=len(pairs), readable=len(wins), wins=sum(w for _, w in wins),
                ties=sum(w == .5 for _, w in wins), macro=_mean(_means(wins)))


def _common(r):
    return all(x['logit'] is not None for x in r['methods'].values())


def _tables(rows, mirrors):
    block = [r for r in rows if r['label'] == 'BLOCK']
    sets = dict(block=block, supported=[r for r in block if r['n']],
                missing=[r for r in block if not r['n']],
                silent=[r for r in block if not r['old_alarm']],
                free=[r for r in rows if r['label'] == 'FREE'],
                contact=[r for r in rows if r['label'] == 'CONTACT'],
                single=[r for r in block if r['n'] == 1],
                multi=[r for r in block if r['n'] > 1],
                early_only=[r for r in block if r['n'] and r['early'] == r['n']],
                late_only=[r for r in block if r['n'] and not r['early']],
                mixed=[r for r in block if 0 < r['early'] < r['n']],
                short=[r for r in block if r['slots'] == 3],
                long=[r for r in block if r['slots'] == 7])
    methods = {}
    common = [r for r in rows if _common(r)]
    common_pairs = [(a, b) for a, b in mirrors if _common(a) and _common(b)]
    for m in METHODS:
        v = {k: _counts(subset, m) for k, subset in sets.items()}
        v['sole'] = _counts([r for r in block if r['methods'][m]['kept'] == 1], m)
        v['vs_full'] = _losses(block, m)
        v['reads'] = [sum(int(r['methods'][m]['reads'] == n) for r in rows) for n in range(3)]
        for key, fun, panels in [('risk', _risk, (rows, common)),
                                 ('mirror', _rank, (mirrors, common_pairs))]:
            v[key] = {k: {field: fun(subset, m, field) for field in ('logit', 'fixed')}
                      for k, subset in zip(('all', 'common'), panels)}
        methods[m] = v
    versus = {m: {k: _compare(block, 'joint', m, k) for k in (*STAGES, 'first', 'mass')}
              for m in METHODS if m != 'joint'}
    groups = []
    for j, g in enumerate(sorted({r['g'] for r in block}), 1):
        part = [r for r in block if r['g'] == g]
        groups.append(dict(group=j, n=len(part), supported=sum(int(r['n'] > 0) for r in part),
                           methods={m: _counts(part, m) for m in METHODS},
                           joint_vs={m: {k: _compare(part, 'joint', m, k)
                                         for k in ('kept', 'hit', 'mass')}
                                     for m in METHODS if m != 'joint'}))
    return dict(n=len(rows), mirrors=len(mirrors), groups=groups, methods=methods,
                joint_vs=versus)


def summarize(rows):
    seen = _validate(rows)
    mirrors = list(_mirrors(seen))
    block = [r for r in rows if r['label'] == 'BLOCK']
    if (Counter(r['label'] for r in rows) != dict(BLOCK=139, FREE=617, CONTACT=3)
            or len({r['i'] for r in rows}) != 23 or len({r['g'] for r in rows}) != 11
            or len({(r['i'], r['slots'], r['g']) for r in rows}) != 23
            or len({r['g'] for r in block}) != 9 or sum(r['n'] > 0 for r in block) != 105
            or sum(not r['old_alarm'] for r in block) != 92 or len(mirrors) != 55):
        raise ValueError('C8-G development denominators')
    return _tables(rows, mirrors)

"""Post hoc finite-support decision bounds. No intervention on prior experiments."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

from experiments.E4_02_history.analyze import check, digest, records
from experiments.E4_16_timing import run as archive


SOURCE = Path('outputs/E4_16_timing/run_20261217_115238_308559')
LEVELS = ('current', 'v3', 'quadratic', 'prefix', 'future')
METHODS = ('v3', 'quadratic', 'template')
TIMES = ('early', 'late')
OK = ('FREE', 'CONTACT')
LABELS = (*OK, 'PENETRATION', 'UNKNOWN')


def common(outcomes):
    """Returns all tied feasible choices, then the timing-preserving subset if available.

    Column zero is the requested timing, column one the same-side alternative.
    """
    check(len(outcomes) and all(len(x) == 2 and all(v in LABELS for v in x)
                                for x in outcomes), 'outcomes')
    choices = [i for i in (0, 1) if all(x[i] in OK for x in outcomes)]
    return dict(choices=choices, preferred=choices[:1], exact=0 in choices)


def choose(v3, pred):
    check(len(v3) == len(pred) == 2 and all(v in ('PASS', 'UNKNOWN', 'REJECT') for v in v3)
          and all(v in LABELS for v in pred), 'policy')
    statuses = []
    for d, p in zip(v3, pred, strict=True):
        if d == 'REJECT' or p == 'PENETRATION':
            statuses.append('reject')
        elif d == 'PASS' and p in OK:
            statuses.append('pass')
        else:
            statuses.append('unresolved')
    selected = statuses.index('pass') if 'pass' in statuses else None
    return dict(selected=selected, statuses=statuses)


def requests(histories, actions):
    rows = {(r['seed'], r['world'], r['cid']): r for r in actions}
    seen = {}
    for h in histories:
        seed, w = h['seed'], h['world']
        check(digest(''.join(h['hashes']).encode()) == h['prefix'], 'prefix')
        for side in ('left', 'right'):
            for when in TIMES:
                ids = [when, 'late' if when == 'early' else 'early']
                pair = [rows[seed, w, side+'_'+t] for t in ids]
                v3 = [x['v3']['decision'] for x in pair]
                pred = {m: [x['pred'][m] for x in pair] for m in METHODS[1:]}
                # V3 alone uses just its native decisions.
                policies = {'v3': dict(selected=v3.index('PASS') if 'PASS' in v3 else None,
                                       statuses=[{'PASS': 'pass', 'UNKNOWN': 'unresolved',
                                                  'REJECT': 'reject'}[d] for d in v3])}
                policies.update({m: choose(v3, p) for m, p in pred.items()})
                key = seed, h['prefix'], side, when
                check(seen.setdefault(key, (v3, pred)) == (v3, pred), 'noncausal summaries')
                group = 'empty' if w == 'empty' else ('blind' if w[-1] == '1' else 'main')
                yield dict(seed=seed, world=w, group=group, side=side, requested=when,
                           current=h['hashes'][-1], prefix=h['prefix'], v3=v3, **pred,
                           policies=policies, truth=[r['truth'] for r in pair])


def signature(row, level):
    check(level in LEVELS, 'level')
    fields = [row['current'], tuple(row['v3']), tuple(row['quadratic']), row['prefix'], row['world']]
    return (row['seed'], row['side'], row['requested'], *fields[:LEVELS.index(level)+1])


def attach(items):
    for row in items:
        row['bounds'] = {}
    for level in LEVELS:
        buckets = defaultdict(list)
        for row in items:
            buckets[signature(row, level)].append(row)
        for group in buckets.values():
            answer = common([x['truth'] for x in group])
            for r in group:
                r['bounds'][level] = dict(answer, support=len(group))
    for row in items:
        for a, b in zip(LEVELS, LEVELS[1:]):
            x, y = row['bounds'][a], row['bounds'][b]
            check(set(x['choices']) <= set(y['choices']) and x['support'] >= y['support'],
                  'refinement')
    return items


def describe(items):
    bounds, policies = {}, {}
    for level in LEVELS:
        choices = [r['bounds'][level] for r in items]
        bounds[level] = dict(groups=len({signature(r, level) for r in items}),
                             complete=sum(bool(x['choices']) for x in choices),
                             exact=sum(x['exact'] for x in choices),
                             both=sum(len(x['choices']) == 2 for x in choices),
                             unresolved=sum(not x['choices'] for x in choices))
    for method in METHODS:
        count = Counter()
        for r in items:
            p = r['policies'][method]
            i = p['selected']
            if i is None:
                count['with_unknown' if 'unresolved' in p['statuses'] else 'all_rejected'] += 1
            else:
                state = r['truth'][i]
                count[state] += 1
                count['requested' if i == 0 else 'changed'] += 1
                if state in OK:
                    count['safe_requested' if i == 0 else 'safe_changed'] += 1
        policies[method] = {k: count[k] for k in (*LABELS, 'requested', 'changed', 'safe_requested',
                                                  'safe_changed', 'with_unknown', 'all_rejected')}
    return dict(n=len(items), bounds=bounds, policies=policies)


def summarize(items):
    check(len(items) == 816, 'length')
    total = describe(items)
    by_seed = {str(s): describe([x for x in items if x['seed'] == s]) for s in archive.scene.SEEDS}
    by_group = {g: describe([x for x in items if x['group'] == g]) for g in ('main', 'blind', 'empty')}
    extra = {level: {k: total['bounds'][level][k]-total['bounds'][previous][k]
                     for k in ('complete', 'exact')} for level, previous in
             (('prefix', 'quadratic'), ('future', 'prefix'))}
    return dict(total=total, extra=extra, by_seed=by_seed, by_group=by_group)


def derive():
    for line in (SOURCE/'public.sha256').read_text().splitlines():
        sha, name = line.split('  ', 1)
        check(digest((SOURCE/name).read_bytes()) == sha, name)
    h, a = [records(SOURCE/name) for name in ('histories.jsonl', 'actions.jsonl')]
    check(archive.summarize(h, a) == json.loads((SOURCE/'summary.json').read_text()), 'old totals')
    rows = attach(list(requests(h, a)))
    return rows, summarize(rows)


if __name__ == '__main__':
    dest = Path(sys.argv[1])
    rows, result = derive()
    if sys.argv[2:] == ['check']:
        check(rows == records(dest/'requests.jsonl') and
              result == json.loads((dest/'summary.json').read_text()), 'recount')
        print('recount OK')
    else:
        check(len(sys.argv) == 2, 'unexpected mode')
        dest.mkdir()
        with (dest/'requests.jsonl').open('x') as f:
            for row in rows:
                print(json.dumps(row, allow_nan=False), file=f)
        with (dest/'summary.json').open('x') as f:
            print(json.dumps(result, indent=2, allow_nan=False), file=f)

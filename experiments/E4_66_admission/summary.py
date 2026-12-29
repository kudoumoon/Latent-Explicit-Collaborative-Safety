"""Private call ledger -> data audit counts. No evaluation on held-out calls."""
from collections import Counter, defaultdict
import csv
import json
from math import dist, floor, sqrt
from pathlib import Path
from statistics import mean
import sys


def require(ok, message):
    if not ok:
        raise ValueError(message)


def table(root, name):
    with (root / 'tables' / ('V11_' + name + '.csv')).open(encoding='utf-8-sig') as f:
        yield from csv.DictReader(f)


def groups(rows, key):
    g = defaultdict(list)
    for r in rows:
        g[r[key]].append(r)
    return g


def block(r):
    return r['truth'] == 'BLOCK'


def norm(a):
    return sqrt(sum(x*x for x in a))


def contrast(a, b):
    require({a['arm'], b['arm']} == {'0', '1'} and
            all(a[k] == b[k] for k in ('id','unit','family','task','split','send_bank')),
            'incompatible pair')
    same = dist(a['command'], b['command']) <= 1e-5 and a['protocol'] == b['protocol']
    fixed = same and a['K'] == b['K'] and a['motion'] == b['motion']
    out = {'same_request': same, 'same_motion': a['motion'] == b['motion'],
           'flip': block(a) != block(b), 'fixed': fixed, 'same_query': a['query'] == b['query']}
    for mode, keys in [('rgb', ['rgb']), ('rgbd', ['rgb', 'depth'])]:
        match = {s: all(a[k+s] == b[k+s] for k in keys) for s in ('','13','1')}
        eligible = fixed and out['flip'] and (mode == 'rgb' or a['uv'] == b['uv'])
        for s in match:
            out[mode + '_equal_' + (s or 'all')] = match[s]
        out[mode + '_eligible'] = eligible
        out[mode + '_fixed_query'] = eligible and out['same_query']
        for s in ('1','13'):
            out[mode + '_needs_before_' + s] = eligible and match[s] and not match['']
            out[mode + '_strict_before_' + s] = (eligible and out['same_query'] and
                                                     match[s] and not match[''])
        out[mode + '_unresolved'] = eligible and match['']
        out[mode + '_visible_change'] = eligible and not match['1']
    return out


def describe(rows):
    pairs = groups(rows, 'pair')
    require(len(pairs) == len(groups(rows, 'id')) and all(len(g) in (1,2) for g in pairs.values()),
            'parent correspondence')
    comparisons = [contrast(*g) for g in pairs.values() if len(g) == 2]
    counts = Counter()
    for c in comparisons:
        counts.update({k:int(v) for k,v in c.items()})
    return dict(calls=len(rows), parents=len(pairs), units=len(groups(rows, 'unit')),
                complete=len(comparisons), single=len(pairs)-len(comparisons),
                labels=Counter(r['truth'] for r in rows), pairs=counts,
                spot=sum(r['spot'] for r in rows), banks=sum('actions' in r for r in rows),
                sparse=sum('depth_uv' in r['fields'] for r in rows),
                no_invalid=sum(r['valid'] == r['size'] for r in rows),
                no_valid=sum(not r['valid'] for r in rows),
                invalid=sum(r['size']-r['valid'] for r in rows),
                pixels=sum(r['size'] for r in rows),
                layouts=Counter('x'.join(map(str,r['shape'])) for r in rows),
                extensions=Counter(','.join(r['options']) or 'none' for r in rows))


def duplicates(rows):
    out = {}
    for keys in [('rgb',), ('rgb1',), ('rgb13',), ('rgb','depth'), ('rgb1','depth1'),
                 ('rgb','query'), ('rgb','depth','query'), ('motion',), ('mask',)]:
        g = defaultdict(list)
        for r in rows:
            g[tuple(r[k] for k in keys)].append(r)
        shared = [v for v in g.values() if len({r['split'] for r in v}) > 1]
        out['+'.join(keys)] = dict(distinct=len(g), shared=len(shared),
            dev_shared=sum(r['split']=='dev' for v in shared for r in v),
            opposite_groups=sum(len(set(map(block,v))) > 1 for v in g.values()))
    return out


def shortcut(rows):
    train, dev = ([r for r in rows if r['split'] == s] for s in ('train','dev'))
    def features(r):
        return (r['shape'][0], floor(10 * norm(r['command']) + .5), int('actions' in r))
    out = {}
    for name, indexes in [('majority',()),('frames',(0,)),('length',(1,)),
                          ('bank',(2,)),('combined',(0,1,2))]:
        def key(r):
            return tuple(features(r)[i] for i in indexes)
        bins = defaultdict(list)
        for r in train:
            bins[key(r)].append(block(r))
        pred = {k: mean(g) > .5 for k,g in bins.items()}
        default = mean(map(block,train)) > .5
        def metrics(sample):
            m = Counter()
            for r in sample:
                label = r['truth']
                m[label] += 1
                m['unseen'] += int(key(r) not in pred)
                if pred.get(key(r), default) != block(r):
                    m['error_'+label] += 1
                    m['errors'] += 1
            return m
        out[name] = dict(total=metrics(dev), seen=metrics([r for r in dev if key(r) in pred]),
                         by_family={k:metrics(g) for k,g in groups(dev,'family').items()})
    return out


def bank_counts(rows, banks):
    c = Counter()
    for row in rows:
        if 'actions' not in row:
            continue
        b = sorted(banks[row['id'],row['task'],row['arm']], key=lambda i:int(i['reader']))
        require(row['labels'] == [i['label'] for i in b], 'bank link')
        moving = [(v,s) for v,s in zip(row['actions'],row['labels']) if norm(v)>1e-6]
        danger = [v for v,s in moving if s=='BLOCK']
        safe = [v for v,s in moving if s!='BLOCK']
        contact = [v for v,s in moving if s=='CONTACT']
        c['banks'] += 1
        c['moving'] += len(moving)
        c['mixed'] += int(bool(danger and safe))
        c['with_contact'] += int(bool(contact))
        c['same_length_mixed'] += int(any(abs(norm(a)-norm(z))<=1e-5 for a in danger for z in safe))
        c['same_length_contact_block'] += int(any(abs(norm(a)-norm(z))<=1e-5 for a in danger for z in contact))
        c['change_needed'] += int(block(row))
        c['with_qualified_change'] += int(block(row) and any(i['qualified']=='1' for i in b[2:]))
        c['nominal_34'] += len(b)
    return c


def main(root, folder, diagnostic):
    rows = [json.loads(line) for line in (folder/'calls.jsonl').read_text().splitlines()]
    extra = [json.loads(line) for line in (diagnostic/'arrival.jsonl').read_text().splitlines()]
    require(len(rows)==1576 and len(extra)==4, 'incomplete')
    original = {r['trial']:r for r in rows}
    failures = [r for r in rows if 'error' in r]
    for r in extra:
        prev = original[r['trial']]
        require(prev['task']=='arrival' and prev['family']=='F3', 'diagnostic scope')
        for k in set(prev) - {'spot','error'}:
            require(prev[k] == r[k], 'diagnostic mismatch '+k)
        if 'error' in prev:
            require(prev['spot'] and prev['error'].endswith('ValueError: depth required\n') and
                    r['rgb_failure'].endswith('ValueError: depth required\n'), 'other failure')
            original[r['trial']] = r
    nspot = sum(r['spot'] for r in rows)
    rows = list(original.values())
    require(len(rows)==1576 and all('error' not in r for r in rows), 'unresolved')
    for split in ('train','dev'):
        require(Counter(r['trial'] for r in rows if r['split']==split) ==
                Counter(r['trial'] for r in table(root, 'main_'+split)), 'coverage')
    banks = defaultdict(list)
    for b in table(root,'bank'):
        if b['split'] in ('train','dev'):
            banks[b['id'],b['task'],b['arm']].append(b)
    out = dict(duplicate=duplicates(rows), template=shortcut(rows))
    out['admission'] = dict(initial_failures=len(failures), planned_spots=nspot,
                            diagnostic_calls=len(extra),
                            diagnostic_rgb_errors=sum(bool(r['rgb_failure']) for r in extra))
    for split, subset in [('both',rows), *groups(rows,'split').items()]:
        stats = dict(all=describe(subset), actions=bank_counts(subset,banks))
        for key in ('family','primary','source'):
            stats[key] = {k:describe(g) for k,g in groups(subset,key).items()}
        stats['coverage'] = Counter(r['source'] + '/' + r['family'] for r in subset if r['arm']=='0')
        stats['inventory'] = Counter(r['layer'] + '/' + r['protocol'] for r in table(root,'tracks')
                                     if r['split'] in ('train','dev') and split in ('both',r['split']))
        stats['controlled_depth'] = Counter(r['truth'] for r in table(root,'depth_test')
            if split in ('both',r['split']) and r['cohort']=='main' and r['mode']=='peak' and r['cut']=='8')
        out[split] = stats
    print(json.dumps(out, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == '__main__':
    main(*map(Path,sys.argv[1:]))

"""Stage 2. Evaluate frozen query choices. Truth is joined only after point retrieval."""
import gzip
import json
from pathlib import Path
import sys
import time

import numpy as np

from experiments.E4_64_joint.panel import groups, require, save, sha
from .policy import HEADS, ROUTES, schedule, witness, resolve


def collect(out, bank, folder, pin):
    from experiments.E4_65_feedback.combine import options
    from experiments.E4_65_feedback.memory import TEMP, routes
    require(sha(folder/'lock.json') == pin, 'lock receipt')
    path = folder/'locked.jsonl'
    require(json.loads((folder/'lock.json').read_text()) ==
            {'bank.npz':sha(bank),'locked.jsonl':sha(path)}, 'input changed')
    with np.load(bank, allow_pickle=False) as src:
        data = {k:src[k] for k in ('history','flip','removed','same','same_depth','bank','size')}
    result = out/'events.jsonl.gz'
    with path.open() as source, gzip.open(result, 'xt') as stream:
        for i,line in enumerate(source):
            row = json.loads(line)
            require((row['flip'],row['h'],row['removal']) ==
                    tuple(data[k][i] for k in ('flip','history','removed')), 'join')
            require(bool(data['same'][i]) == bool(row['scores']), 'reuse')
            require(schedule(row['v3'], np.asarray(row['gap'],float), row['scores']) ==
                    row['selected'], 'selection replay')
            record = data['bank'][i]
            allowed = np.flatnonzero(options(record,data['size'][i])['merged'])
            require(len(allowed) <= TEMP+13 and not ((allowed>=TEMP)&(allowed<TEMP+13)).any(),
                    'capacity or extra sensor')
            pts = record['p'][allowed]
            paths = routes(np.array(row['axes']))
            def probe(j):
                idx = witness(pts, paths[j])
                return int(allowed[idx]) if idx >= 0 else -1
            # Equal-query methods share the response for an identical (history, path).
            selected = sorted(set(row['selected'].values()) - {-1})
            selected_hits = {j:probe(j) for j in selected}
            hits = [probe(j) if v=='PASS' else -1 for j,v in enumerate(row['v3'])]
            require(all(hits[j] == idx for j,idx in selected_hits.items()), 'probe mismatch')
            row.update(hit=hits, same_depth=bool(data['same_depth'][i]), points=len(pts))
            print(json.dumps(row, allow_nan=False), file=stream)
    return result


def count(a):
    return int(np.count_nonzero(a))


def evaluate_panel(rows, truth, thin, fold, eligible):
    y = truth == 'PENETRATION'
    c = truth == 'CONTACT'
    pair = y[:,:3] != y[:,3:]
    hard = ((thin[:,:3] & c[:,3:]) | (thin[:,3:] & c[:,:3]))
    require(not np.any(hard & ~pair), 'pair definition')
    v = np.array([r['v3'] for r in rows])
    direct = np.array([r['physical'] for r in rows]) == 'CONTACT'
    support = np.array([r['hit'] for r in rows]) >= 0
    passed = v=='PASS'
    require(not (support & ~passed).any(), 'support outside scope')
    nr = passed.sum(1)
    expected = (support & y).sum(1) / np.maximum(1,nr)
    expected_loss = (support & ~y).sum(1) / np.maximum(1,nr)
    info = dict(histories=len(rows), actions=y.size, danger=count(y), contact=count(c),
                free=count(truth=='FREE'), mixed=count(pair), thin8=count(hard),
                eligible_histories=count(nr), all_queries=int(nr.sum()),
                uniform_danger=float(expected.sum()), uniform_normal=float(expected_loss.sum()),
                pass_contact_witness=count(passed & direct & c),
                pass_contact_spurious=count(passed & direct & y), metrics={}, heads={}, paired={})
    methods = info['metrics']

    def measure(name, d):
        allow, reject, hold = d=='PASS', d=='REJECT', d=='UNKNOWN'
        correct = (allow & ~y) | (reject & y)
        both = correct[:,:3] & correct[:,3:]
        methods[name] = dict(false_pass=count(y & allow), danger_reject=count(y & reject),
            danger_hold=count(y & hold), normal_reject=count(~y & reject),
            normal_hold=count(~y & hold), normal_pass=count(~y & allow),
            contact_reject=count(c & reject), contact_hold=count(c & hold),
            contact_pass=count(c & allow), mixed_correct=count(both & pair),
            thin8_correct=count(both & hard), thin8_pass=count(hard & (allow[:,:3] & allow[:,3:])),
            both_danger_correct=count(both & y[:,:3] & y[:,3:]),
            both_normal_correct=count(both & ~y[:,:3] & ~y[:,3:]))
        require(count(allow)+count(reject)+count(hold) == y.size, 'unknown class')
        return correct

    base = measure('v3', v)
    def check_policy(name, mask):
        accept_old = resolve(v,mask,False)
        correct = measure(name, accept_old)
        measure(name+'_hold',resolve(v,mask,True))
        return correct

    strongest = check_policy('all',support)
    policies = {}
    for k in ROUTES if eligible else ('gap','length'):
        chosen = np.array([r['selected'][k] for r in rows])
        mask = chosen[:,None] == np.arange(6)
        require(np.array_equal(mask.sum(1), nr>0) and not (mask & ~passed).any(), 'query count')
        policies[k] = check_policy('one_'+k,mask & support)
    if eligible:
        for k in HEADS:
            scores = np.array([r['scores'][k] for r in rows])
            threshold = {'av':np.log(2.),'joint':.5,'positive':0.,'feedback':0.}[k]
            alarm = scores >= threshold
            correct = measure('head_'+k,np.where(alarm,'REJECT','PASS'))
            high = alarm & passed
            low = ~alarm & y
            strict = np.where(y[:,:3], scores[:,:3] > scores[:,3:], scores[:,3:] > scores[:,:3])
            wrong = hard & ~strict
            def fixed(a):
                return count(wrong & a[:,:3] & a[:,3:])
            info['heads'][k] = dict(mixed_rank=count(pair & strict), thin8_rank=count(hard & strict),
                wrong_correct_v3=fixed(base), wrong_correct_full=fixed(strongest),
                wrong_correct_one=fixed(policies[k]), low_danger=count(low),
                low_rejected_v3=count(low & (v=='REJECT')), low_hold_v3=count(low & (v=='UNKNOWN')),
                low_extra_full=count(low & support), high_measured_contact=count(high & c & direct),
                high_other_contact=count(high & c & ~direct), high_free=count(high & ~y & ~c),
                high_danger_pass_v3=count(high & y), high_danger_pass_full=count(high & y & ~support),
                gained_full=count(~correct & strongest), lost_full=count(correct & ~strongest),
                unknown_high=count(alarm & (v=='UNKNOWN')), unknown_low=count(~alarm & (v=='UNKNOWN')))
            for ref in ('gap','length','swap_'+k):
                win = policies[k] & ~policies[ref] & y
                loss = ~policies[k] & policies[ref] & y
                info['paired'][k+'_vs_'+ref] = dict(wins=count(win), losses=count(loss),
                    net_per_layout=[count(win[fold==j])-count(loss[fold==j]) for j in range(6)])
    return info


def score(path):
    with gzip.open(path,'rt') as f:
        records = [json.loads(line) for line in f]
    by_id = {(r['flip'],r['h'],r['removal']):r for r in records}
    require(len(records)==len(by_id)==5880, 'coverage')
    env, names, fold, observed, truth = groups()
    truth = truth.reshape(-1,6)
    thin = np.array([float(r['radius']) == .008 and
                     round((float(r['length'])-float(r['first']))*100)==8 for r in env]).reshape(-1,6)
    out = dict(layouts=names)
    for f,key in enumerate(('original','reverse')):
        static = [by_id[f,h,0] for h in range(len(observed))]
        moved = [by_id[f,h,1] for h in np.flatnonzero(observed)]
        for r in static:
            require(set(r['scores']) == set(HEADS), 'static coverage')
        panels = {'observed':[r for r in static if observed[r['h']]],
                  'missing':[r for r in static if not observed[r['h']]], 'static':static,
                  'removed':moved, 'removed_same':[r for r in moved if r['scores']],
                  'removed_changed':[r for r in moved if not r['scores']]}
        out[key] = {}
        for tag,rows in panels.items():
            if not rows:
                out[key][tag] = {'histories':0}
                continue
            idx = [r['h'] for r in rows]
            removed = tag.startswith('removed')
            targets = np.full((len(rows),6),'FREE') if removed else truth[idx]
            boundary = np.zeros_like(targets,bool) if removed else thin[idx]
            out[key][tag] = evaluate_panel(rows,targets,boundary,fold[idx],
                                           not removed or tag=='removed_same')
        out[key]['same_all_sensors'] = sum(bool(r['scores']) and r['same_depth'] for r in moved)
    return out


if __name__ == '__main__':
    target, bank_path, lock_dir = map(Path,sys.argv[1:4])
    start = time.perf_counter()
    events = collect(target,bank_path,lock_dir,sys.argv[4])
    print('queries sealed', sha(events), time.perf_counter()-start,flush=True)
    save(target/'results.json', score(events))
    save(target/'done.json', {p.name:sha(p) for p in (events,target/'results.json')})

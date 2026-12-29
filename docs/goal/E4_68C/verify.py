"""Check public E4.68-C receipts and independently score the published ledgers.

Run with Python 3.10+ from any directory. The manifest is relative to the repo.
This cannot regenerate private sensor data, predictions or physical replies.
"""
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import fmean


ROOT = Path(__file__).resolve().parent
DANGER = 'PENETRATION'
C5 = [(i, s, j) for i in range(168) for s in range(2) for j in range(3)]
V11 = [(i, a) for i in range(23) for a in range(34) if a != 1]


def need(ok, tag):
    if not ok:
        raise ValueError(tag)


def check(summary, tag, **values):
    for key, value in values.items():
        actual = summary[key]
        same = actual == value
        if isinstance(value, float):
            same = math.isclose(actual, value, abs_tol=1e-12, rel_tol=1e-10)
        need(same, (tag, key, actual, value))


def read(name):
    return json.loads((ROOT / name).read_bytes())


def rows(name):
    with (ROOT / name).open(newline='', encoding='utf-8') as stream:
        yield from csv.DictReader(stream, delimiter='\t' if name.endswith('.tsv') else ',')


def grouped(name, *keys):
    groups = defaultdict(list)
    for r in rows(name):
        label = r[keys[0]] if len(keys) == 1 else tuple(r[k] for k in keys)
        groups[label].append(r)
    return groups


def verify_file(path, pin, csv_receipt=False):
    blob = path.read_bytes()
    # Original csv.writer files used either LF or CRLF. Git stores public LF.
    if csv_receipt and hashlib.sha256(blob).hexdigest() != pin:
        blob = blob.replace(b'\n', b'\r\n')
    need(hashlib.sha256(blob).hexdigest() == pin, path.name)


def receipts():
    paths = set()
    for line in (ROOT / 'public.sha256').read_text().splitlines():
        pin, rel = line.split('  ', 1)
        path = ROOT.parents[2] / rel
        need(path not in paths and path.resolve().is_relative_to(ROOT.parents[2]), rel)
        paths.add(path)
        verify_file(path, pin)
    need(all(f in paths for f in ROOT.iterdir() if f.is_file() and f.name != 'public.sha256'),
         'manifest coverage')
    runs, commands = list(rows('runs.csv')), list(rows('commands.tsv'))
    pins = {r['task']: r['receipt'] for r in runs}
    need(len(pins) == len(runs) == len({r['run'] for r in runs}) and
         list(pins) == [c['task'] for c in commands], 'run and command roster')
    need({f.name for f in ROOT.glob('*.receipt.json')} ==
         {job+'.receipt.json' for job, pin in pins.items() if pin}, 'receipt roster')
    models = read('c68eval1.receipt.json')['models']
    for r, cmd in zip(runs, commands):
        job, pin = r['task'], r['receipt']
        if not pin:
            need(r['exit'] != '0' or cmd['module'] == 'test', job)
            continue
        verify_file(ROOT / (job+'.receipt.json'), pin)
        record = read(job+'.receipt.json')
        aliases = {'summary': '.json', 'fits': '.train.json', 'training': '.train.json',
                   'seal': '.seal.json', 'config': '.config.json'}
        for key, suffix in aliases.items():
            if key in record:
                verify_file(ROOT / (job+suffix), record[key])
        for key, digest in record.get('files', {}).items():
            if key.endswith('.csv') or key in ('queues.json', 'requests.jsonl'):
                verify_file(ROOT / (job+'.'+key), digest, key.endswith('.csv'))
            elif key.removesuffix('.json') in aliases:
                verify_file(ROOT / (job+aliases[key.removesuffix('.json')]), digest)
        if 'fits' in record:
            traces = read(job+'.train.json')
            check(record, job, teacher=pins['c68prep1'], epochs=24)
            for arm in record['arms']:
                need(models[arm+str(record['seed'])] == pin, (job, arm))
                for fold in range(6):
                    trace = traces[arm+str(fold)]
                    check(trace, job, held=list(range(28*fold, 28*fold+28)))
                    need(len(trace['losses']) == 24 and all(map(math.isfinite, trace['losses'])), job)
        if job in ('c68dispatch1', 'c68memory1', 'c68probe1', 'c68eval2'):
            need(record['inputs' if job == 'c68probe1' else 'models'] == models, job)
    print(len(runs), 'jobs. Nonzero exits:', [r['task'] for r in runs if r['exit'] != '0'])


def action(r):
    return int(r['history']), int(r['side']), int(r['prefix'])


def alarms():
    report = read('c68eval1.json')
    groups = grouped('c68eval1.actions.csv', 'model')
    need(len(groups) == 36 and groups.keys() == report.keys() ==
         read('c68eval1.receipt.json')['models'].keys(), 'C5 models')
    ref = {action(r): (r['truth'], r['V3']) for r in groups['split6801']}
    need(Counter(ref.values()) == {(DANGER, 'PASS'): 28, (DANGER, 'REJECT'): 368,
                                   ('FREE', 'PASS'): 568, ('CONTACT', 'PASS'): 44}, 'C5 labels')
    danger = {u for u, (y, _) in ref.items() if y == DANGER}
    permit = {u for u, (_, b) in ref.items() if b == 'PASS'}
    pairs = defaultdict(list)
    for u in C5:
        i, s, j = u
        if u in danger and (i, 1-s, j) not in danger:
            pairs['side'].append((u, (i, 1-s, j)))
        anchor = i-i%7, s, j
        if (u in danger) != (anchor in danger):
            pairs['event'].append((u, anchor) if u in danger else (anchor, u))
    need([len(pairs[k]) for k in ('side', 'event')] == [132, 96], 'C5 pairs')
    pred = {}
    for name, group in groups.items():
        need([action(r) for r in group] == C5, name)
        pred[name] = {u: (float(r['risk']), r['tile'], int(r['points'])) for u, r in zip(C5, group)}
        for u, r in zip(C5, group):
            need(ref[u] == (r['truth'], r['V3']) and 0 <= pred[name][u][0] <= 1, (name, u))
    def first(keys):
        return {u for u in keys if (*u[:2], u[2]-1) not in keys}

    def split(keys):
        return [len(keys & permit), len(keys - permit)]

    for name, data in pred.items():
        p = {u: v[0] for u, v in data.items()}
        high = {u for u in C5 if p[u] >= .5}
        hits = {u for u in C5 if data[u][2] > 0}
        need(hits <= danger, name)
        errors = {u: (p[u]-(u in danger))**2 for u in C5}
        before = {u for u in danger if pred['split'+name[-4:]][u][0] >= .5}
        missing = (danger-high) & permit
        check(report[name], name, n=len(C5), brier=fmean(errors.values()),
              brier_permit=fmean(errors[u] for u in permit), miss=len(danger-high),
              miss_permit=len(missing), hit_permit=len(hits & permit),
              misses_by_family=[sum(u[0]//28 == k for u in missing) for k in range(6)],
              free=sum(ref[u][0] == 'FREE' for u in high), contact=sum(ref[u][0] == 'CONTACT' for u in high),
              first_hit=len(hits), missed_but_hit=len(hits-high), first_dangers=len(first(danger)),
              first_correct=len(first(danger) & first(high)), lost_vs_B=split(before-high),
              rescued_vs_B=split((danger & high)-before))
        for k, cases in pairs.items():
            wins = [a for a, b in cases if p[a] > p[b]]
            check(report[name][k], (name, k), rank=len(wins), hit_rank=sum(u in hits for u in wins),
                  both=sum(a in high and b not in high for a, b in cases))
    return ref, pred


def corrections(item, key, calls, first, second):
    n = first+second
    check(item, key, total=calls, pixels=calls*1024, fixed_first=first, fixed_second=second,
          fixed=n, unsafe_pass=28-n, normal_pass=612, normal_reject=0)


def dispatch(ref, pred):
    report = read('c68dispatch1.json')
    gates = report['gate']
    groups = grouped('c68dispatch1.dispatch_requests.csv', 'model', 'stage')
    need(groups.keys() == {(m, s) for m in pred for s in ('center', 'self')}, 'gate roster')
    for (model, stage), group in groups.items():
        need([action(r) for r in group] == C5, (model, stage))
        calls, fixed = Counter(), Counter()
        center = stage == 'center'
        for u, r in zip(C5, group):
            y, base = ref[u]
            p, tile, points = pred[model][u]
            need((y, base, p) == (r['truth'], r['V3'], float(r['p'])), (model, u))
            allowed = base == 'PASS'
            high, q = allowed and p >= .5, allowed and float(r['q']) >= .5
            first = allowed if center else high or q
            retry = high and r['count1'] == '0' and r['refuted1'] == '0'
            need(bool(r['first']) == bool(r['count1']) == first and
                 bool(r['second']) == bool(r['count2']) == retry, (model, u))
            if first:
                need(r['first'] == r['proposal'] and (center or
                     (r['first'], int(r['count1'])) == (tile, points)), (model, u))
            if retry:
                need(r['second'] == r['post_site'] != r['first'], (model, u))
            hit1, hit2 = int(r['count1'] or 0) > 0, int(r['count2'] or 0) > 0
            need(r['final'] == ('REJECT' if hit1 or hit2 else base)
                 and (y == DANGER or r['final'] == 'PASS'), (model, u))
            for rule, paid in [('risk', high), ('q', q), ('union', first), ('retry', retry)]:
                calls[rule] += paid
                fixed[rule] += paid and (hit2 if rule == 'retry' else hit1)
        for rule in (['center'] if center else ['risk', 'q', 'union']):
            key = 'center' if center else model+'__'+rule
            k = 'union' if center else rule
            corrections(gates[key], key, calls[k], fixed[k], 0)
        key = model+('__center_prior_at_post' if center else '__retry_post')
        check(gates[key], key, first=calls['union'], second=calls['retry'])
        corrections(gates[key], key, calls['union']+calls['retry'], fixed['union'], fixed['retry'])
    # All unsafe V3 permits are indexed. Only charged ranks may change a verdict.
    queues = grouped('c68dispatch1.dispatch_disagreements.csv', 'policy')
    need(set(queues) == {k+'__'+p for k in ('direct', 'center') for p in report[k]}, 'queue roster')
    unsafe = {u for u in ref if ref[u] == (DANGER, 'PASS')}
    for key, group in queues.items():
        stage, name = key.split('__', 1)
        need(len(group) == len(unsafe) and {action(r) for r in group} == unsafe, key)
        for cap, item in report[stage][name].items():
            counts = [sum(0 < int(r['rank'+j] or 0) <= int(cap) and int(r['count'+j]) > 0
                          for r in group) for j in '12']
            corrections(item, (key, cap), int(cap), *counts)


def memory(ref):
    profiles = read('c68memory1.json')['policies']
    groups = grouped('c68memory1.memory_requests.csv', 'arm')
    need(groups.keys() == profiles.keys(), 'write roster')
    caps = (28, 56, 112, 336)
    orders, benefits = {}, {}
    for name, group in groups.items():
        order, gains, score = [], {}, {}
        writes = inc = 0
        for rank, r in enumerate(group, 1):
            i, s = int(r['history']), int(r['side'])
            key = 2*i+s
            order.append(key)
            score[key] = float(r['priority'])
            need(rank == int(r['rank']), name)
            changed = []
            for j, suffix in enumerate(('04', '06', '08')):
                y, base = ref[i, s, j]
                paid = int(r['paid_'+suffix])
                new = base == 'PASS' and paid > 0
                need((y, base, base) == (r['truth_'+suffix], r['base_'+suffix], r['removed_'+suffix])
                     and (not new or y == DANGER) and r['after_'+suffix] ==
                     ('REJECT' if new else base), (name, key, suffix))
                changed.append(new)
            gains[key] = changed[1:]
            need(int(r['incremental_write']) == any(changed) <= int(r['entry_write']), (name, key))
            writes += int(r['entry_write'])
            inc += any(changed)
            if rank in caps:
                item = profiles[name][str(rank)]
                by_length = list(map(sum, zip(*gains.values())))
                n = sum(by_length)
                check(item, name, calls=rank, pixels=rank*1024, writes=writes, incremental_writes=inc,
                      duplicate_writes=writes-inc, fixed=n, fixed_by_length=by_length,
                      normal_lost=0, removed_to_pass=n, lost_paid_proof=0)
                check(item['all_actions'], name, unsafe_pass=28-n, normal_pass=612)
        need(order == sorted(range(336), key=lambda k: -score[k]), name)
        orders[name], benefits[name] = order, gains
    seen = set()
    for r in rows('c68memory1.memory_cross.csv'):
        q, s, n = r['queue'], r['site'], int(r['cap'])
        need(n in caps and (q, s, n) not in seen, (q, s, n))
        seen.add((q, s, n))
        paid = [benefits[s][k] for k in orders[q][:n]]
        need([*map(sum, zip(*paid)), sum(map(any, paid)), 0] == [int(r[k]) for k in
             ('fixed_06', 'fixed_08', 'fixed_directions', 'normal_lost')], (q, s, n))
    need(len(seen) == len(groups)**2*len(caps), 'crossed write budgets')


def exchanges(pred):
    report = read('c68probe1.json')['models']
    sites = grouped('c68probe1.group_sites.csv', 'model', 'pair', 'direction')
    groups = grouped('c68probe1.groups.csv', 'model')
    need(groups.keys() == report.keys() and len(groups) == 15, 'exchange roster')
    for name, group in groups.items():
        counts = defaultdict(Counter)
        for r in group:
            pair, direction = r['pair'], r['direction']
            rows = sites.pop((name, pair, direction))
            sign = 1 if direction == 'add' else -1
            u = (int(r['normal' if sign == 1 else 'danger']), int(r['side']),
                 ('0.4', '0.6', '0.8').index(r['metres']))
            before = float(r['before'])
            need(len(rows) == int(r['supports']) and
                 math.isclose(pred[name][u][0], 1/(1+math.exp(-before))) and
                 math.isclose(math.fsum(float(x['shapley']) for x in rows),
                              float(r['support_delta']), abs_tol=1e-11), (name, pair))
            for arm in report[name]['all']['arms']:
                if r[arm+'_after']:
                    after = float(r[arm+'_after'])
                    cross = sign*((after >= 0)-(before >= 0))
                    need(cross == int(r[arm+'_cross']), (name, pair, arm))
                    for event in ('all', r['event']):
                        counts[event, arm][pair] += cross
        for (event, arm), hits in counts.items():
            check(report[name][event]['arms'][arm], (name, event, arm), n=len(hits),
                  both_cross=sum(v == 2 for v in hits.values()))
    need(not sites, 'unused exchange sites')


def v11():
    transfer = read('c68trans1.json')['single']
    refine = read('c68refine1.json')
    warnings = grouped('c68trans1.warnings.csv', 'arm')
    sites = grouped('c68refine1.nominations.csv', 'arm')
    queues = grouped('c68refine1.queues.csv', 'arm')
    need((len(warnings), len(sites), len(queues)) == (24, 21, 9) and
         warnings.keys() == transfer.keys() and sites.keys() == refine['sites'].keys()
         and queues.keys() == refine['queues'].keys() == refine['cross'].keys(), 'V11 arms')
    ref = warnings['H2401']
    labels = [(r['group'], r['truth'], r['any_support']) for r in ref]
    bins = defaultdict(set)
    for u, (_, y, support) in zip(V11, labels):
        kind = ('witnessed' if support == '1' else 'missing') if y == 'BLOCK' else y.lower()
        bins[kind].add(u)
    need({k: len(v) for k, v in bins.items()} == dict(witnessed=105, missing=34, free=617,
         contact=3), 'V11 denominators')
    block = bins['missing'] | bins['witnessed']
    outside = {u for u, r in zip(V11, ref) if r['group'] != '105'} & bins['missing']
    pairs = [(u, v) for u in block for v in bins['free'] if u[0] == v[0] and abs(u[1]-v[1]) == 14
             and min(u[1], v[1]) >= 6]
    need(len(pairs) == 55 and len(outside) == 18, 'V11 mirrors and group exclusion')
    hits, four_hits = {}, {}
    for source in (warnings, sites):
        for arm, group in source.items():
            need([(int(r['history']), int(r['action'])) for r in group] == V11 and
                 [(r['group'], r['truth'], r['any_support']) for r in group] == labels, arm)
            first, four = [{u for u, r in zip(V11, group) if r[field] == '1'}
                           for field in ('first_proof', 'four_proof')]
            need(first <= four <= bins['witnessed'], arm)
            if source is sites:
                check(refine['sites'][arm], arm, first=len(first), four=len(four))
                hits[arm] = first
                four_hits[arm] = four
                continue
            p = {u: float(r['p']) for u, r in zip(V11, group)}
            alarm = {u for u in V11 if p[u] >= .5}
            top = set()
            for j in range(0, len(V11), 33):
                top.update(sorted(V11[j:j+33], key=p.get, reverse=True)[:4])
            for u, r in zip(V11, group):
                need(0 <= p[u] <= 1 and int(r['alert']) == (u in alarm) and
                     int(r['selected']) == (u in top), (arm, u))
            error = fmean((p[u]-(u in block))**2 for u in V11)
            counts = {k: len(v & alarm) for k, v in bins.items()}
            check(transfer[arm], arm, alert=counts, risk_brier=error,
                  top4={k: len(v & top) for k, v in bins.items()}, first_hit=len(first),
                  four_hit=len(four), queued_hit=len(first & top), mirror=sum(p[u] > p[v] for u, v in pairs),
                  missing_mirror=sum(p[u] > p[v] and u in bins['missing'] for u, v in pairs),
                  missing_alert_outside_105=len(alarm & outside), missing_top4_outside_105=len(top & outside))
            if arm in queues:
                for old, queue, nom in zip(group, queues[arm], sites[arm], strict=True):
                    need(all(old[k] == v for k, v in queue.items()) and
                         all(old[k] == v for k, v in nom.items()), ('frozen V11', arm))
                check(refine['queues'][arm], arm, eligible=len(top & bins['witnessed']),
                      risk_brier=error, alert=counts)
    for arm, table in refine['cross'].items():
        top = {u for u, r in zip(V11, queues[arm]) if r['selected'] == '1'}
        alarm = {u for u, r in zip(V11, queues[arm]) if r['alert'] == '1'}
        for site, item in table.items():
            first = hits[site+arm[-4:]]
            check(item, (arm, site), hit=len(first & top), queued_unalerted=len((first & top)-alarm),
                  all_unalerted=len(first-alarm))
    witnessed = defaultdict(set)
    for u, r in zip(V11, ref):
        if u in bins['witnessed']:
            witnessed[r['group']].add(u)
    for pair, table in refine['paired'].items():
        other = pair.split('_vs_')[1]
        seed = other[-4:]
        top = {u for u, r in zip(V11, queues['geo'+seed]) if r['selected'] == '1'}
        for key, item in table.items():
            results = four_hits if key == 'four' else hits
            a, b = results['rayH'+seed], results[other]
            if key == 'queued':
                a, b = a & top, b & top
            by_group = {g: [len(v), len((a-b) & v), len((b-a) & v)] for g, v in witnessed.items()}
            check(item, pair, group_n_gain_loss=by_group, gain=len(a-b), loss=len(b-a),
                  macro_delta=fmean((x-y)/n for n, x, y in by_group.values()))


def supplement(ref, pred):
    result = read('c68eval2.json')
    valid = [u for u in C5 if ref[u][1] == 'PASS']
    unsafe = [u for u in valid if ref[u][0] == DANGER]
    need(result['danger'] == [sum(i//28 == k for i, _, _ in unsafe) for k in range(6)], 'fold')
    ledgers = grouped('gates.csv', 'model')
    choices = grouped('c68eval2.choices.csv', 'model')
    need(choices.keys() == pred.keys() == ledgers.keys(), 'C2b models')
    for m, ledger in ledgers.items():
        need([action(z) for z in ledger] == valid, m)
        need([action(z) for z in choices[m]] == unsafe, m)
        calls, hits = Counter(), Counter()
        for z in ledger:
            u = action(z)
            risk, _, count = pred[m][u]
            p, s, n, center, refuted, post, q, again = (
                int(z[k]) for k in 'p source count center refuted post q next_count'.split())
            need((p, n) == (risk >= .5, count) and (center == 0) == (again >= 0), (m, u))
            need(u in unsafe or max(n, center, again) == 0, (m, u))
            for stage, claim, masks in [
                    ('gate', n, dict(p=p, source=s, either=p or s)),
                    ('follow', again, dict(prior=p, post=post, q=q, union=post or q,
                                           prior_q=p or q, stop_refute=(post or q) and not refuted))]:
                for key, bit in masks.items():
                    active = bit and (stage == 'gate' or center == 0)
                    calls[stage, key] += int(active)
                    hits[stage, key] += int(active and claim > 0)
        for (stage, key), n in calls.items():
            check(result[stage][m+'__'+key], (m, key), calls=n, hits=hits[stage, key])
        for rank, policy, column in [('p', m+'__risk', 'count'), ('q', m+'__q', 'count'),
                                     ('pq', m+'__pq', 'count'), ('p_rgb', m+'__risk_C16_RGB', 'rgb_count'),
                                     ('geometry', 'geometry', 'geometry_count')]:
            for cap, by_family in enumerate(result['local'][policy], 1):
                fixed = Counter(int(z['family']) for z in choices[m]
                                if int(z['rank_'+rank]) <= cap and int(z[column]) > 0)
                need(by_family == [fixed[k] for k in range(6)], (policy, cap))


def main():
    receipts()
    ref, pred = alarms()
    dispatch(ref, pred)
    supplement(ref, pred)
    memory(ref)
    exchanges(pred)
    v11()
    print('OK. Public hashes, C5 alarms, C2b, paid checks, write budgets, exchanges and V11 queues.')


if __name__ == '__main__':
    main()

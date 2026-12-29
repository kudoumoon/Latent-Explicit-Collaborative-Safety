"""E4.68-B. Recompute public C5 claims with the Python standard library.

This verifies receipts and published ledgers. The SHA-256 references to private
weights and sensor arrays do not substitute for regeneration from those assets.
"""
from collections import Counter, defaultdict
from pathlib import Path
import csv
import hashlib
import json
import math


ROOT = Path(__file__).resolve().parent
LENGTHS = ('0.4', '0.6', '0.8')
DANGER = 'PENETRATION'
SEEDS = (6801, 6802, 6803)
ARMS = ('split', 'isolated', 'survival', 'set', 'credit', 'geo', 'geo_credit')


def need(ok, tag):
    if not ok:
        raise ValueError(tag)


def close(a, b, tag):
    need(math.isclose(a, b, rel_tol=1e-10, abs_tol=1e-11), (tag, a, b))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(name):
    return json.loads((ROOT/name).read_bytes())


def rows(name):
    with (ROOT/name).open(newline='') as f:
        yield from csv.DictReader(f)


def grouped(name, key):
    result = defaultdict(list)
    for r in rows(name):
        result[r[key]].append(r)
    return result


def check_file(name, pin):
    blob = (ROOT/name).read_bytes()
    # Public CSV uses LF. The original csv.writer used CRLF in several jobs.
    if name.endswith('.csv') and hashlib.sha256(blob).hexdigest() != pin:
        blob = blob.replace(b'\n', b'\r\n')
    need(hashlib.sha256(blob).hexdigest() == pin, name)


def check_fold(f, k, label):
    need(f['held'] == list(range(28*k, 28*(k+1))), label)
    need(len(bytes.fromhex(f['weights'])) == 32 and len(f['losses']) == 24 and
         all(math.isfinite(x) for x in f['losses']), label)


def check_receipts(roster):
    seen = set()
    capture = sha(ROOT.parent/'E4_68A/a68capture3.receipt.json')
    for run in roster:
        name, pin = run['task'], run['receipt']
        if not pin:
            need(name.startswith('b68test') or run['exit'] != '0', name)
            continue
        check_file(name+'.receipt.json', pin)
        record = read(name+'.receipt.json')
        for key, suffix in [('summary', '.json'), ('training', '.train.json'),
                            ('fits', '.train.json'), ('seal', '.seal.json')]:
            if key in record:
                check_file(name+suffix, record[key])
        for key, h in record.get('files', {}).items():
            if key == 'summary.json':
                check_file(name+'.json', h)
            elif key.endswith('.csv') or key in ('requests.jsonl', 'queues.json'):
                check_file(name+'.'+key, h)
        if 'fits' in record and run['exit'] == '0':
            fits = read(name+'.train.json')
            need(record['epochs'] == 24 and record['capture'] == capture, name)
            need(set(fits) == {a+str(k) for a in record['arms'] for k in range(6)}, name)
            for a in record['arms']:
                for k in range(6):
                    slot = (a, record['seed'], k)
                    need(slot not in seen, slot)
                    check_fold(fits[a+str(k)], k, slot)
                    seen.add(slot)
        if name.startswith('b68ctrl') and run['exit'] == '0':
            fits = read(name+'.train.json')
            for a in record['modes']:
                for seed in SEEDS:
                    for k in range(6):
                        slot = f'{a}{seed}_{k}.pt'
                        check_fold(fits[slot], k, slot)
    need(seen == {(a, s, k) for a in ARMS for s in SEEDS for k in range(6)}, 'B1 folds')


def provenance():
    paths = set()
    for line in (ROOT/'public.sha256').read_text().splitlines():
        h, path = line.split('  ', 1)
        file = ROOT.parents[2]/path
        need(file not in paths and sha(file) == h, path)
        paths.add(file)
    for file in ROOT.iterdir():
        if file.is_file() and file.name != 'public.sha256':
            need(file in paths, file.name)
    roster = list(rows('runs.csv'))
    need(len({r['run'] for r in roster}) == len({r['task'] for r in roster}) == len(roster),
         'unique tasks and directories')
    check_receipts(roster)
    return len(roster), [r['task'] for r in roster if r['exit'] != '0']


def probability(task='b68score1'):
    report = read(task+'.json')
    data = list(rows(task+'.probability.csv'))
    keys = [(int(r['history']), int(r['side']), LENGTHS.index(r['length'])) for r in data]
    need(keys == [(i, s, j) for i in range(168) for s in range(2) for j in range(3)], 'grid')
    truth = dict(zip(keys, (r['truth'] for r in data)))
    need(Counter(truth.values()) == {DANGER:396, 'FREE':568, 'CONTACT':44}, 'C5')
    pairs = defaultdict(list)
    for u in keys:
        i, s, j = u
        for kind, v in [('event', (i-i%7, s, j)), ('side', (i, 1-s, j))]:
            if kind == 'side' and s == 1:
                continue
            a, b = truth[u] == DANGER, truth[v] == DANGER
            if a != b:
                pairs[kind].append((u, v) if a else (v, u))
    need(len(pairs['side']) == 132 and len(pairs['event']) == 96, 'pair counts')
    predictions = {}
    for model, item in report['error'].items():
        p = {u: float(r[model]) for u, r in zip(keys, data)}
        predictions[model] = p
        need(all(0 <= v <= 1 for v in p.values()), model)
        t = item['total']
        err = math.fsum((p[u]-(truth[u] == DANGER))**2 for u in keys)
        close(err/len(keys), t['brier'], model)
        for label, field in [(DANGER,'miss'), ('FREE','false_free'), ('CONTACT','false_contact')]:
            n = sum((p[u] >= .5) != (label == DANGER) for u in keys if truth[u] == label)
            need(n == t[field], (model, field))
        for kind, cases in pairs.items():
            wins = [(p[u], p[v]) for u, v in cases if p[u] > p[v]]
            partition = Counter('below' if a < .5 else 'above' if b >= .5 else 'straddle'
                                for a, b in wins)
            need(item[kind]['win'] == len(wins) and all(item[kind][k] == partition[k]
                 for k in ('below', 'above', 'straddle')), (model, kind))
    return report, truth, predictions


def decisions(report, truth, predictions, task='b68score1'):
    gates = report['decisions']['gates']
    groups = grouped(task+'.decisions.csv', 'model')
    arms = ('A', *ARMS) if task == 'b68score1' else ('pixels', 'wrong', 'geometry')
    need(set(groups) == {a+str(s) for a in arms if a != 'isolated' for s in SEEDS},
         'dual entry roster')
    for name, group in groups.items():
        seen, calls, fixed = set(), Counter(), Counter()
        for r in group:
            u = tuple(int(r[k]) for k in ('history', 'side', 'prefix'))
            seen.add(u)
            need(r['truth'] == truth[u], u)
            close(float(r['alarm']), predictions[name][u], u)
            allowed = r['before'] == 'PASS'
            first = allowed and max(float(r['alarm']), float(r['q'])) >= .5
            second = (allowed and int(r['center_count']) == 0 and
                      max(float(r['updated']), float(r['updated_q'])) >= .5)
            for key, expected in [('self', first), ('center', allowed), ('second', second)]:
                address = r[key if key == 'center' else key+'_tile']
                need(bool(address) == bool(r[key+'_count']) == expected, (name, u, key))
            need((not first or r['self_tile'] == r['proposal']) and
                 (not second or r['second_tile'] == r['next_proposal'] != r['center']), u)
            for stage, final, fields in [('self', 'self_final', ['self']),
                                         ('post', 'center_final', ['center', 'second'])]:
                hit = any(int(r[k+'_count'] or 0) > 0 for k in fields)
                need(r[final] == ('REJECT' if hit else r['before']), u)
                need(truth[u] == DANGER or r[final] == 'PASS', u)
                calls[stage] += sum(bool(r[k+'_count']) for k in fields)
                fixed[stage] += allowed and hit
        need(seen == set(truth) and len(group) == len(seen), name)
        for stage in calls:
            target = gates[stage][name]['union']
            need((calls[stage], fixed[stage], 28-fixed[stage]) ==
                 (target['total'], target['fixed'], target['unsafe_pass']), (name, stage))


def exchanges(predictions, task='b68group1'):
    report = read(task+'.json')['models']
    sites = defaultdict(list)
    for r in rows(task+'.group_sites.csv'):
        sites[r['model'], r['pair'], r['direction']].append(r)
    groups = grouped(task+'.groups.csv', 'model')
    need(groups.keys() == report.keys(), 'exchange roster')
    for model, group in groups.items():
        keys = set()
        for r in group:
            pair, d = r['pair'], r['direction']
            keys.add((int(pair), d))
            sign = 1 if d == 'add' else -1
            before = float(r['before'])
            i = int(r['normal' if sign == 1 else 'danger'])
            u = i, int(r['side']), LENGTHS.index(r['metres'])
            close(1/(1+math.exp(-before)), predictions[model][u], (model, pair))
            records = sites.pop((model, pair, d))
            need(len(records) == int(r['supports']), (model, pair))
            close(math.fsum(float(a['shapley']) for a in records),
                  float(r['support_delta']), (model, pair))
            for arm in report[model]['all']['arms']:
                if r[arm+'_after']:
                    z = float(r[arm+'_after'])
                    close(sign*(z-before), float(r[arm+'_delta']), (model, pair, arm))
                    need(sign*((z >= 0)-(before >= 0)) == int(r[arm+'_cross']), (model, pair))
        need(len(keys) == len(group) == 192, model)
        for event, n in [('all',96), ('remove',60), ('move',36)]:
            subset = [r for r in group if event == 'all' or r['event'] == event]
            need(len(subset) == n*2, (model, event))
            for arm, item in report[model][event]['arms'].items():
                valid = [r for r in subset if r[arm+'_cross']]
                hits = Counter(r['pair'] for r in valid if r[arm+'_cross'] == '1')
                need(len(valid) == item['n']*2 and sum(v == 2 for v in hits.values()) ==
                     item['both_cross'], (model, event, arm))
    need(not sites, 'unused exchange sites')


def memory(task='b68memory1'):
    profiles = read(task+'.json')['policies']
    panel = grouped(task+'.memory_requests.csv', 'arm')
    need(panel.keys() == profiles.keys(), 'write roster')
    effects, orders, scores = {}, {}, {}
    caps = (28, 56, 112, 336)
    for arm, group in panel.items():
        order, benefit, score = [], {}, {}
        for rank, r in enumerate(group, 1):
            k = 2*int(r['history'])+int(r['side'])
            order.append(k)
            score[k] = float(r['priority'])
            need(int(r['rank']) == rank and (rank == 1 or score[k] <= score[order[-2]]), arm)
            changes = []
            for a in ('06', '08'):
                changed = r['base_'+a] == 'PASS' and r['after_'+a] == 'REJECT'
                if changed:
                    need(r['truth_'+a] == DANGER and int(r['paid_'+a]) > 0 and
                         r['removed_'+a] == 'PASS', (arm, k))
                changes.append(int(changed))
            benefit[k] = tuple(changes)
            need(bool(sum(changes)) == bool(int(r['incremental_write'])), (arm, k))
        need(sorted(order) == list(range(336)), arm)
        effects[arm], orders[arm], scores[arm] = benefit, order, score
        for cap in caps:
            item = profiles[arm][str(cap)]
            fixed = sum(sum(benefit[k]) for k in order[:cap])
            writes = sum(any(benefit[k]) for k in order[:cap])
            need((item['calls'], item['pixels'], item['fixed'], item['incremental_writes'],
                  item['normal_lost']) == (cap, cap*1024, fixed, writes, 0), (arm, cap))
            need(item['all_actions']['unsafe_pass'] == 28-fixed, (arm, cap))
    seen = set()
    for r in rows(task+'.memory_cross.csv'):
        q, s, cap = r['queue'], r['site'], int(r['cap'])
        need((q, s, cap) not in seen and int(r['normal_lost']) == 0, (q, s, cap))
        seen.add((q, s, cap))
        order, benefit = orders[q], effects[s]
        for j, field in enumerate(('fixed_06', 'fixed_08')):
            need(sum(benefit[k][j] for k in order[:cap]) == int(r[field]), (q, s, cap))
        need(sum(any(benefit[k]) for k in order[:cap]) == int(r['fixed_directions']), (q, s, cap))
        at = scores[q][order[cap-1]]
        tied = sorted(sum(benefit[k]) for k in order if scores[q][k] == at)
        above = [k for k in order if scores[q][k] > at]
        fixed = sum(sum(benefit[k]) for k in above)
        n = cap-len(above)
        need((len(tied), n, fixed+sum(tied[:n]), fixed+sum(tied[-n:])) ==
             tuple(int(r[f]) for f in ('tie_n', 'tie_k', 'tie_low', 'tie_high')), (q, s, cap))
        close(fixed+n*sum(tied)/len(tied), float(r['tie_expected']), (q, s, cap))
    need(seen == {(q, s, cap) for q in panel for s in panel for cap in caps}, 'crossed policies')


def demo(predictions, task='b68demo1', model='set6801'):
    report = read(task+'.json')
    visits, paid, forecasts = set(), Counter(), {}
    for line in (ROOT/(task+'.requests.jsonl')).read_text().splitlines():
        r = json.loads(line)
        direction = r['history'], r['side']
        if 'gap' in r:
            key = direction, r['gap']
            need(key not in forecasts, key)
            forecasts[key] = r['tile']
            continue
        u = (*direction, r['prefix'])
        close(r['prior']['risk'], predictions[model][u], u)
        mode = 'center' if r['center'] else 'self'
        need((u, mode) not in visits, u)
        visits.add((u, mode))
        paid[mode] += len(r['reads'])
        hit = any(t['count'][-1] > 0 for t in r['reads'])
        need(r['final'] == ('REJECT' if hit else r['initial']), u)
    need(len(visits) == report['requests'] == 2016 and len(forecasts) == 672, 'demo coverage')
    need(all(paid[m] == report[m]['reads'] for m in ('self', 'center')), 'demo charges')
    changed = sum(forecasts[(i, s), False] != forecasts[(i, s), True]
                  for i in range(168) for s in range(2))
    need(changed == report['gap_changes'], 'demo forecast changes')


def warnings(task):
    summary = read(task+'.json')['single']
    groups = grouped(task+'.warnings.csv', 'arm')
    need(groups.keys() == summary.keys()-{'risk__C4'}, task)
    for arm, group in groups.items():
        item = summary[arm]
        keys, picked, categories = set(), Counter(), Counter()
        hits = {'alert': Counter(), 'top4': Counter()}
        err = 0.
        for r in group:
            i, a = int(r['history']), int(r['action'])
            keys.add((i, a))
            p, danger = float(r['p']), r['truth'] == 'BLOCK'
            kind = ('witnessed' if int(r['any_support']) else 'missing') if danger else r['truth'].lower()
            categories[kind] += 1
            need(0 <= p <= 1 and int(r['alert']) == (p >= .5) and a != 1, (arm, i, a))
            err += (p-danger)**2
            picked[i] += int(r['selected'])
            hits['alert'][kind] += int(r['alert'])
            hits['top4'][kind] += int(r['selected'])
        need(len(keys) == len(group) == 759 and picked == {i:4 for i in range(23)}, arm)
        need(categories == dict(witnessed=105, missing=34, free=617, contact=3), arm)
        for key, table in hits.items():
            need(dict(table) == item[key], (arm, key))
        close(err/len(group), item['risk_brier'], arm)


def main():
    n, failures = provenance()
    report, truth, predictions = probability()
    decisions(report, truth, predictions)
    exchanges(predictions)
    memory()
    demo(predictions)
    demo(predictions, 'b68candidate1', 'split6801')
    sensors, y, ps = probability('b68sensor1')
    need(y == truth, 'matched sensor labels')
    decisions(sensors, y, ps, 'b68sensor1')
    exchanges(predictions, 'b68extra1')
    memory('b68bridge1')
    import within
    need(within.run() == read('within.json'), 'held families')
    for run in rows('runs.csv'):
        if run['task'].startswith('b68warn') and run['exit'] == '0':
            warnings(run['task'])
    peak = 0.
    for x, y in zip(rows('b68warn2.warnings.csv'), rows('b68warncpu2.warnings.csv'), strict=True):
        peak = max(peak, abs(float(x.pop('p'))-float(y.pop('p'))))
        need(x == y, 'V11 paired actions')
    print('V11 max absolute probability difference', peak)
    print(f'OK. {n} recorded jobs, failures {failures}, 126 B1 and 54 B5 folds, C5 risk and payments, '
          'group interventions, memory budgets and crossed policies.')


if __name__ == '__main__':
    main()

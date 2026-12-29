"""Check C14 public evidence, registered protocols, counts and paired identities."""
import csv
from hashlib import sha256
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PLANS = dict(A='targets', B='contribution intervene', C='affinity regression regression',
             D='link outcomes', E_surface='surface_age', E_free='free', F='replay substitute',
             G='binding', H='overlap', I='slate attrition', J='dense', K='bounds',
             L='pairing pairing pairing')


def check(test, name):
    if not test:
        raise ValueError(name)


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def verify():
    tasks, data = {}, {}
    for line in (ROOT/'public.sha256').read_text().splitlines():
        pin, name = line.split('  ')
        check(sha(ROOT/name) == pin, name)
    for stage, names in PLANS.items():
        folder = ROOT/stage
        data[stage] = json.loads((folder/'summary.json').read_bytes())
        with (folder/'runs.csv').open() as f:
            jobs = list(csv.DictReader(f))
        for name, job in zip(names.split(), jobs, strict=True):
            task = job['task']
            check(task not in tasks and job['device'] == 'cpu'
                  and job['start_utc'] <= job['end_utc'], task)
            check(job['protocol_sha256'] == sha(ROOT/(name+'.md')), task+' method')
            tasks[task] = int(job['exit'])
            check(job['evidence'] == ('log' if tasks[task] else 'done.json'), task+' receipt')
            for k in [k for k in job if k.endswith('_sha256')]:
                check(len(bytes.fromhex(job[k])) == 32, task+' '+k)
    check(len(tasks) == 21 and {k: v for k, v in tasks.items() if v} == {'cu27joint1': 1},
          'run count')
    a, b, c, d, e, f, g, h, i, j, k, l = [data[x] for x in
        'A B C D E_surface F G H I J K L'.split()]
    check(not a['shared_scenes'] and a['dev']['near']['n'] == 130, 'A')
    z = b['nearby']['population']
    check([z['unique'], z['grid']['unique'], z['read']['unique']] == [111, 83, 4], 'B')
    check(c['population']['eligible'] == 4651 and c['population']['valid'] == 90*144, 'C')
    for table in c['errors'].values():
        for stat in table.values():
            for metric, delta in stat['H_minus'].items():
                if delta['n'] and delta['n'] == table['H'][metric]['n'] == stat[metric]['n']:
                    check(abs(table['H'][metric]['macro']-stat[metric]['macro']
                              -delta['macro']) < 1.e-10, 'motion delta')
    check(d['max_base_error'] == 0., 'D baseline')
    for name, u in d['risk'].items():
        for key, n in [('within', 856), ('across', 180)]:
            check(sum(u[key][m] for m in ('ordered', 'tie', 'wrong')) == n, name)
        check(sum(u['main'][m] for m in ('primary', 'tie', 'loss')) == 415, name)
    for name, u in d['capture'].items():
        counts = [u[str(t)]['BLOCK']['hits'] for t in (1, 4, 12, 144)]
        check(counts == sorted(counts) and counts[-1] == 91, name)
    for key, v in e['roles']['all']['by_label'].items():
        for pair, values in v['changes'].items():
            left, right = (e['modes'].index(x) for x in pair.split('_to_'))
            neither, plus, minus, both = values['any_address']
            check(both+minus == v['any_hits'][left] and both+plus == v['any_hits'][right]
                  and neither+plus+minus+both == v['candidates'], key)
    for key in ('BLOCK', 'BLOCK_missing', 'BLOCK_witness'):
        v = h[key]
        q = data['E_free']['population'][key]
        check(v['n'] == v['tested']+v['untested'] and v['scheduled'] ==
              q['candidate']['entered']['candidates']+q['candidate']['both']['candidates'], key)
        for label in ('surface', 'proposed'):
            table = v[label]
            check(table['both']+table['left_only'] == v['scheduled']
                  and table['right_only']+table['neither'] == v['n']-v['scheduled'], label)
    check(h['BLOCK_missing']['surface']['left_only'] == j['missing']['n'] == 18, 'H & J')
    check(f['all_cells']['H']['absolute'] == d['risk']['H']['absolute'], 'F replay')
    for name, model in g.items():
        check(model['verified_logits'] == 12*3060, 'G replay')
        for size, places in model['by_budget'].items():
            series = places['BLOCK']['offsets']
            check(len(series) == 12 and series[0]['hits'] == d['capture'][name][size]['BLOCK']['hits'],
                  'G registration')
            for record in series:
                check(record['both']+record['lost'] == series[0]['hits']
                      and record['both']+record['gained'] == record['hits'], 'G changes')
    for key, items in i['coverage'].items():
        t = i['stages'][key]
        check(t['selected'] == items['near_reveal']['hits'] and t['available'] ==
              t['positive_lost']+t['no_positive_lost']+t['selected'], key)
        for method, rec in items.items():
            for ref, pair in rec.get('vs', {}).items():
                check(pair['both']+pair['lost'] == items[ref]['hits']
                      and pair['both']+pair['gained'] == rec['hits'], 'I paired')
    for name in ('missing', 'control'):
        check(sum(j[name]['past_proof'].values()) == j[name]['n'], 'J')
        for window, result in k[name].items():
            check(sum(value['n'] for value in result.values()) == j[name]['n']
                  and result['certified']['n'] == j[name]['windows'][window]['proved'], 'K')
            if result['excluded']['n']:
                check(result['excluded']['lower'][0]-1.e-7 >= .199, 'exclusion')
    check(len(l['order']) == len(l['hits']) == 151, 'L protocols')
    for name, order in l['order'].items():
        for key, n in [('within', 856), ('across', 180), ('main', 415)]:
            check(order[key]['ordered']+order[key]['ties'] <= order[key]['n'] == n, name)
        for row in l['hits'][name].values():
            check(row['BLOCK']['hits'] == row['proposed']['hits'] <= 91, 'L coverage')
    print('C14 public checks OK, 21 receipts including 1 failed attempt, 13 sets of summaries')


if __name__ == '__main__':
    verify()

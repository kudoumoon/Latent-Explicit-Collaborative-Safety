"""Reconcile C23 public receipts and counts. No simulator, weights or test set needed."""
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SCENES = ('inward', 'fixed', 'outward')
TOTALS = ((322, 325, 1), (223, 366, 59), (134, 514, 0))


def check(condition, key):
    if not condition:
        raise ValueError(key)


def receipts():
    tasks = ['ct28' + k for k in 'b1 c1 d1 a1 e1 f1 f2 f3 h1 g1 i1 i2'.split()]
    failures = {'ct28f1', 'ct28f2'}
    names = {'runs.csv', 'commands.tsv'} | {k + '.json' for k in tasks if k not in failures}
    for line in (ROOT / 'public.sha256').read_text().splitlines():
        digest, name = line.split()
        names.remove(name)
        check(digest == hashlib.sha256((ROOT / name).read_bytes()).hexdigest(), name)
    check(not names, names)
    commands = (ROOT / 'commands.tsv').read_text().splitlines()
    check([s.split('\t')[0] for s in commands] == tasks, 'commands')
    rows = list(csv.DictReader((ROOT / 'runs.csv').read_text().splitlines()))
    check([r['task'] for r in rows] == tasks and len({r['run'] for r in rows}) == len(tasks), 'runs')
    for row in rows:
        failed = row['task'] in failures
        check(row['exit'] == ('1' if failed else '0'), row['task'])
        check(row['evidence'] == ('log' if failed else 'done.json'), row['task'])
        check(row['start_utc'] <= row['end_utc'] and row['device'] == 'cpu', row['task'])
    return {k[4:]: json.loads((ROOT / (k + '.json')).read_bytes()) for k in tasks if k not in failures}


def learn(data):
    a, f, h = (data[k] for k in ('a1', 'f3', 'h1'))
    check(a['population']['slate'] == 91 and a['population']['pending_slate'] == 34, 'slate')
    for obj in (a, f):
        for name, card in obj['risk'].items():
            for axis, n in (('within', 856), ('across', 180)):
                check(sum(card[axis][k] for k in ('ordered', 'wrong', 'tie')) == n, name)
            charge = obj['budget'][name]
            check(charge['selected'] == 352 and charge['eligible'] == 2348, name)
            check(all(row['requests'] == 1408 for row in charge['sources'].values()), name)
            for panel in ('within', 'across'):
                ref = obj['fixed'][panel]
                if name in ref:
                    row = ref[name]
                    check(row['fixed'] == ref['A']['fixed']+row['wins']-row['losses']
                          and sum(row['scene_delta']) == row['wins']-row['losses'], name)
    w = a['fixed']['within']
    check((w['possible'], w['actions']) == (369, 89), 'available')
    check([w[k]['fixed'] for k in ('A', 'H', 'roll', 'G')] == [177, 193, 199, 211], 'fixed')
    check([a['joint']['within'][k]['joint'] for k in ('C17', 'A', 'H', 'roll')] ==
          [184, 177, 198, 204], 'joint')
    check(sum(w['H']['scene_delta'])-w['H']['scene_delta'][14] == -1, 'one scene')
    for tag in ('A', 'H', 'C17'):
        check(a['budget'][tag]['sources'][tag]['hit'] == 23, 'queue')
    check(a['budget']['H']['sources']['H']['without_alarm'] == 20, 'separate entry')
    check([f['joint']['within'][k]['joint'] for k in ('base', 'H', 'opposite', 'next')]
          == [198, 196, 196, 196], 'training intervention')
    check(f['training']['mask']['true']['proof_donors'] == 14707, 'donors')
    for tag, total, keep in [('all', 251, 149), ('one', 40, 21)]:
        row = h[tag]
        check(row['matched']['n'] == keep and row['unmatched']['n'] == total-keep, tag)
        check(row['no_clean_target']['n']+row['no_control']['n'] == total-keep, tag)
    check(h['all']['matched']['actions'] == 35 and h['one']['matched']['actions'] == 5, 'clusters')
    d = data['d1']
    check(d['cf_matched_histories'] == dict(train=231, dev=90) and not d['pixel_correspondence_verified'],
          'catalogue')
    for split, n in [('train', 29), ('dev', 9)]:
        overlap = d['diverse_by_cf'][split][split]
        check(overlap['history_key'] == 0 and overlap['raw_scene'] == n, 'eligibility')


def matrix(row, sizes):
    m = row['table']
    for key, n in zip(('PENETRATION', 'FREE', 'CONTACT'), sizes):
        check(sum(m[key+'_'+k] for k in ('PASS', 'REJECT', 'UNKNOWN')) == n, key)
    check(m['PENETRATION_PASS'] == m['CONTACT_REJECT'] == m['FREE_REJECT'] == 0, 'unsafe verdict')


def retention(data):
    b = data['b1']
    c, e = data['c1'], data['e1']
    errors, changed = 0, 0
    for scene, old, new, times in zip(SCENES, TOTALS, [(78, 66, 0), (54, 78, 12), (30, 114, 0)],
                                      (2, 4, 6)):
        for tag, arm in b['policies'].items():
            v = arm[scene]
            matrix(v, old)
            check(v['columns'] == 648*416+189*64+v['second']*64, tag)
            if tag != 'E3_16':
                check(v['table'] == b['policies']['equal_16'][scene]['table'], tag)
        prior = c['branches'][scene]['policies']
        current = e['branches'][scene]
        for tag, v in prior.items():
            matrix(v, new)
            check(v['read'] == 144*416+(48+v['second'])*64, tag)
        for tag, v in current['policies'].items():
            matrix(v, new)
            check(v['table'] == prior['full' if tag == 'ordinal' else tag]['table'], tag)
            check(v['unsafe_backup'] == v['execution_penetrations'] == 0, tag)
        z = current['policies']['ordinal']
        check(z['second'] == times and z['payload_bytes'] == 128, scene)
        check(z['read'] == prior['e3']['read']+64*times, scene)
        changed += z['normal_pass']-prior['e3']['normal_pass']
        errors += current['cell_errors']
    check(errors == 0 and changed == 4, 'prefix transfer')
    check(sum(row['possible_cells'] for row in e['branches'].values()) == 1106798, 'grid count')


def dispatch(data):
    g = data['g1']
    check(len(g['policies']) == 13, 'arms')
    for k, arm in g['policies'].items():
        for s, totals, n in zip(SCENES, TOTALS, (37, 63, 114)):
            row = arm[s]
            matrix(row, totals)
            check(row['second'] == n and row['columns'] == 648*416+189*64+32*n, 'paid')
            check(row['unsafe_backup'] == row['execution_penetrations'] == row['late'] == 0, k)
            check(row['lost_reject'] == 0 and row['lost_pass'] ==
                  (3 if k == 'spread' and s == 'outward' else 0), k)
            if k != 'spread':
                check(row['table'] == data['b1']['policies']['greedy_64'][s]['table'], k)
    for tag, n in [('H_easy', 46), ('H_hard', 84)]:
        pair = g['paired'][tag]['equal']
        check(pair['changed'] == n and pair['gain'] == pair['loss'] == 0, tag)
    check(sum(x['columns'] for x in g['policies']['first'].values()) == 851840, 'total')
    check(g['resources']['compressed']['fits128'] == 375, 'storage control')


def access(data):
    z = data['i1']
    check((z['prior_proof'], z['prior_control'], z['exact_flags']) == (3, 92, 0), 'entry')
    for k, n, m in (('all', 43, 12), ('one', 3, 1)):
        panel = z[k]
        check((panel['matched']['n'], panel['matched']['actions']) == (n, m), k)
        check(panel['excluded']['n']+n == panel['eligible']['n'], k)
    row = z['all']['equal']['true']
    check(row['positive_actions'] == row['negative_actions'] == 6
          and row['omit_range'][0] < 0 < row['omit_range'][1], 'equal access')


    t = data['i2']
    check(t['all']['matched'] == z['all']['matched'] and t['one']['matched'] == z['one']['matched'],
          'I2 matched support')
    cost = t['balance']
    check(cost['changed'] == 12 and cost['counts']['mean'] < cost['prior']['mean']
          and cost['counts']['equal'] == 0, 'balance residual')
    row = t['all']['equal']['true']
    check(row['positive_actions'] == row['negative_actions'] == 6
          and row['omit_range'][0] < 0 < row['omit_range'][1], 'I2 sign')


if __name__ == '__main__':
    results = receipts()
    learn(results)
    retention(results)
    dispatch(results)
    access(results)
    print('C23 public checks passed. 10 summaries, 2 failed runs, paired denominators and budgets.')

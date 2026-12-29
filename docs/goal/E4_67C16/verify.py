"""Public consistency checks. No access to raw frames, checkpoints or test splits."""
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PROTOCOL = dict(A='gaps', B='motion', C1='decision', C2='decision', D='controlled',
                E='cheap', F='exchange', G='bounds', H='scope')


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(name):
    return hashlib.sha256((ROOT/name).read_bytes()).hexdigest()


def receipts():
    files = set()
    for line in (ROOT/'public.sha256').read_text().splitlines():
        pin, path = line.split('  ')
        require(path not in files and sha(path) == pin, path)
        files.add(path)
    require(files == {'commands.tsv'} | {k+'/'+n for k in PROTOCOL
                                         for n in ('summary.json', 'runs.csv')}, 'public set')
    jobs, data = {}, {}
    for stage, name in PROTOCOL.items():
        data[stage] = json.loads((ROOT/stage/'summary.json').read_bytes())
        with (ROOT/stage/'runs.csv').open() as f:
            row, = csv.DictReader(f)
        job = row['task']
        require(job not in jobs and row['exit'] == '0' and row['device'] == 'cpu'
                and row['evidence'] == 'done.json' and row['start_utc'] <= row['end_utc']
                and row['protocol_sha256'] == sha(name+'.md'), job)
        require(len(bytes.fromhex(row['commit'])) == 20 and all(
            len(bytes.fromhex(v)) == 32 for k, v in row.items() if k.endswith('_sha256')), job)
        jobs[job] = row
    with (ROOT/'commands.tsv').open() as f:
        commands = list(csv.DictReader(f, delimiter='\t'))
    require(len(jobs) == len(commands) == 9 and {r['job'] for r in commands} == set(jobs),
            'commands')
    for cmd in commands:
        args = cmd['arguments'].split()
        for j, word in enumerate(args):
            if word.startswith('C16/'):
                parent = jobs['cw28'+word[4:]]
                pin = args[j+1]
                if word == 'C16/gaps1' and cmd['module'] == 'score':
                    import ast
                    code = ROOT.parents[2]/'experiments/E4_67C16_value/score.py'
                    values = [ast.literal_eval(n.value) for n in ast.parse(code.read_text()).body
                              if isinstance(n, ast.Assign) and getattr(n.targets[0], 'id', '') == 'PIN']
                    pin, = values
                require(pin == parent['evidence_sha256'] and
                        parent['end_utc'] <= jobs[cmd['job']]['start_utc'], 'dependency')
    return data


def main():
    p = receipts()
    a = p['A']['panels']
    require([a[k]['n'] for k in ('BLOCK', 'absent', 'pc_missed', 'matched_grid', 'both_37',
                                 'miss_all44', 'miss_all44_absent', 'miss_all44_pc')]
            == [228, 86, 37, 37, 17, 116, 73, 31], 'silence')
    for key, row in a.items():
        require(all(sum(row[k].values()) == row['n'] for k in ('v3', 'physical', 'sources'))
                and sum(row['by_scene']) == sum(row['by_action']) == row['n'], key)
    b = p['B']
    require(b['unique_history_addresses']*b['velocities'] == b['fitted_curves']
            and b['fitted_curves']*34 == b['candidate_sweeps'], 'motion')
    c, pre = p['C2'], p['C1']
    require(len(c['combined']) == 810 and c['strata']['grid']['exhaustive'] == 0
            and c['strata']['BLOCK']['exhaustive'] == 3 and c['strata']['FREE']['exhaustive'] == 8,
            'sweep')
    for key, row in c['combined'].items():
        q, plan = key.rsplit('/', 1)
        take = c['queue'][q]
        require(row['BLOCK'][3] == 0 and row['distinct'] <= row['read'] <= 4*take['count'],
                key)
        for group in ('BLOCK', 'FREE', 'CONTACT', 'navigation', 'silent', 'ticket_danger'):
            proof, cv, related, static, joint = row[group]
            require(max(proof, cv, static) <= take[group] and related <= min(proof, cv)
                    and joint <= min(proof, static), key+' '+group)
        if q.startswith('33/'):
            require(row['read'] == pre['plans'][plan]['read'] and
                    sum(row[g][3] for g in ('BLOCK', 'FREE', 'CONTACT', 'navigation'))
                    == pre['plans'][plan]['hit'], 'full queue')
    require(c['combined']['4/H/joint_H']['BLOCK'] == [21, 20, 13, 0, 0]
            and c['combined']['4/X/joint_geo']['BLOCK'] == [23, 22, 15, 0, 0], 'primary')
    old, e, f, g = p['D']['results'], p['E'], p['F'], p['G']
    require(old['V3']['unsafe_pass'] == 28 and all(v['fixed'] == 4 for v in e['results'].values())
            and e['opportunities']['shared_top_max'] == 28, 'coarse verification')
    for key in p['D']['methods']:
        require(f['wide']['results'][key]['table'] == old[key]['table'], 'D replay '+key)
    for name, hits in [('wide', 140), ('both', 396)]:
        panel = f[name]
        for key, row in panel['results'].items():
            require(row['normal_pass'] == 612 and row['fixed']+row['unsafe_pass'] == 28
                    and sum(row['table'].values()) == 1008, name+' '+key)
        for key in ('H', 'rgb_delta'):
            require(panel['results'][key]['penetration_hits'] == hits
                    and panel['results'][key]['fixed'] == 28, key)
        require(panel['compared']['H']['rgb_delta']['hit_gain'] ==
                panel['compared']['H']['rgb_delta']['hit_loss'] == 0, 'paired')
    for v in g['bounds'].values():
        for row in v.values():
            require(sum(row['prior_by_layout']) == row['prior'] and
                    row['prior']+sum(row['gain_by_layout']) == row['adaptive'], 'oracle sums')
    require(g['bounds']['miss']['one']['prior'] == g['bounds']['miss']['one']['adaptive'] == 28
            and g['bounds']['danger']['both']['prior'] == 392 and
            g['bounds']['danger']['both']['adaptive'] == 396, 'diagnostic bounds')
    scope = p['H']
    for i, key in enumerate(('global', 'union', 'wide', 'complete')):
        item = scope[key]
        require(item['both']['fixed'] == (8, 12, 12, 28)[i]
                and item['both']['normal_pass'] == 612
                and item['both']['table'] == item['restricted']['table'], 'selection scope')
    require(scope['wide']['zero']['actions'] == 528
            and scope['wide']['zero']['unsafe_pass'] == 16
            and scope['wide']['own_side_peak_limit'] == [12, 28]
            and scope['complete']['restricted']['table'] == f['wide']['results']['rgb_delta']['table'],
            'ties and bridge')
    print('C16 public consistency OK. 9 receipts, 810 combinations, 2 controlled budget rules.')


if __name__ == '__main__':
    main()

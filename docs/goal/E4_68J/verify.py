"""Recompute public checks (stdlib only). Not a replacement for the sealed raw data."""
from hashlib import sha256
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
FILES = HERE/'results'


def require(ok, key):
    if not ok:
        raise ValueError(key)


def read(name):
    return json.loads((FILES/(name+'.json')).read_bytes())


def verify():
    runs = read('runs')
    failed = []
    for name, row in runs.items():
        require(len(row['commit']) == 40 and row['start'] <= row['end']
                and row['branch'] == 'research/e4-v2', name)
        if row['exit']:
            failed.append(name)
            continue
        if name.startswith('j68test'):
            require(len(row['tests']) >= 2, 'suite')
            continue
        require(sha256((FILES/(name+'.json')).read_bytes()).hexdigest() ==
                row['hashes']['done.json'], name)
    require('j68source1' in failed, 'failed job missing')

    def pin(job):
        return runs[job]['hashes']['done.json']

    fits = 0
    for fit, score in [('j68fit1', 'j68eval1'), ('j68source2', 'j68eval3')]:
        trained, report = read(fit), read(score)
        require(report['fit'] == pin(fit) and report['modes'] == trained['modes']
                and trained['seeds'] == [6801, 6802, 6803] and trained['epochs'] == 10,
                'training receipt')
        for key, digest in trained['files'].items():
            require(digest == runs[fit]['hashes'][key], key)
        fits += sum(key.endswith('.pt') for key in trained['files'])
        for modes in report['results'].values():
            for row in modes.values():
                for name, r in row.items():
                    require(r['missed'] == r['stable_miss'] + r['dynamic_miss'], name)
                    for key in ('missed', 'false_free', 'false_contact'):
                        diff = r['vs_g4'][key]
                        require(sum(diff['parents']) == diff['net'], key)
        require(report['results']['g4']['mean']['paid']['missed'] == 159, 'I8')
    require(fits == 144, 'total folds')
    first = read('j68eval1')['results']
    require(first['g4'] == first['replay'], 'G4 replay')
    require(read('j68edit1')['fit'] == pin('j68fit1'), 'counterfactual fit')
    for key in ('j68read1', 'j68read2'):
        require(read(key)['exchange'] == pin('j68edit1'), key)
    for mode, case in read('j68read2')['results'].items():
        for group in ('selected', 'matched'):
            require(case[group]['mass']['n'] == 2652, mode)
            for factor in ('site', 'vote', 'both'):
                r = case[group][factor]
                require(r['did']['n'] == 62 and r['all']['n'] == 90 and
                        sum(r['donor'].values()) == sum(r['receiver'].values())
                        == r['warning_changes_2652'], factor)
    proof = read('j68proof1')
    require(proof['evaluation'] == pin('j68eval3') and proof['fit'] == pin('j68source2')
            and proof['owners'] == read('j68own1')['owners'], 'proof chain')
    require(proof['counts'] == dict(fixed_only=249, active_only=54, both=42, free=977,
                                    contact=4), 'owner census')
    for mode, seeds in proof['results'].items():
        for seed, row in seeds.items():
            for stage in ('heads', 'paid_heads'):
                for group, total in proof['counts'].items():
                    x = row[stage][group]
                    require(sum(x.values()) == total*2 and x['n'] == total, group)
            for stage in ('guard', 'risk', 'paid'):
                r = row[stage]
                require(r['stable_miss'] + r['dynamic_miss'] == r['missed'], mode)
                for key in ('missed', 'false_free', 'false_contact'):
                    require(sum(r['parents'][key]['parents']) == r['parents'][key]['net'], key)
    residual = read('j68judge1')
    require(read('j68late1')['count'] == 144 and residual['fit'] == pin('j68late1'), 'J4 receipt')
    for step, arms in residual['results'].items():
        for key in ('missed', 'false_free', 'false_contact'):
            ref = arms['I']['mean'][key]
            for case in arms.values():
                data = case['mean']
                require(data[key] == ref + sum(data['vs_I'][key]['parents']), step)
    final = read('j68chain1')
    require(final['fit'] == read('j68eval4')['fit'] == pin('j68source3')
            and final['old'] == pin('j68source2') and final['evaluation'] == pin('j68eval4'), 'J5')
    files = read('j68source3')['files']
    require(sum(name.endswith('.pt') for name in files) == 84 and
            all(runs['j68source3']['hashes'][name] == h for name, h in files.items()), 'J5 weights')
    for mode, cases in final['results'].items():
        for seed, item in cases.items():
            for key in ('risk', 'guard'):
                v = item[key]
                require(v['missed'] == v['dynamic_miss'] + v['stable_miss'] and
                        sum(v['vs_I']['missed']['parents']) == v['missed'] -
                        proof['results']['source'][seed][key]['missed']
                        + proof['results']['source'][seed][key]['parents']['missed']['net'], mode)
                if mode == 'frozen':
                    require(all(lost == 0 for added, lost in v['vs_J3'].values()), 'frozen monotonicity')
    print('J verified', len(runs), 'jobs, failed:', failed, 'J1+J3 fits:', fits)


if __name__ == '__main__':
    verify()

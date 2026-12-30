"""Check public receipts, split alignment and count identities using Python stdlib."""
from hashlib import sha256
import json
from pathlib import Path

FILES = Path(__file__).resolve().parent/'results'


def require(ok, key):
    if not ok:
        raise ValueError(key)


def read(name):
    return json.loads((FILES/(name+'.json')).read_bytes())


def verify():
    runs = read('runs')
    require([key for key,v in runs.items() if v['exit']] == ['k68field1'], 'retained failure')
    require(len(runs) == 12, 'roster')
    for name, row in runs.items():
        require(row['branch'] == 'research/e4-v2' and len(row['commit']) == 40 and
                row['start'] <= row['end'], name)
        if not row['exit'] and not name.startswith('k68test'):
            require(sha256((FILES/(name+'.json')).read_bytes()).hexdigest() ==
                    row['hashes']['done.json'], name)
        elif name.startswith('k68test'):
            require(len(row['tests']) == 2, 'suite')
    require(runs['k68test4']['tests'][0] == 20, 'latest K tests')

    def pin(job):
        return runs['k68'+job]['hashes']['done.json']

    fields, fit, audit, combine, final, dispute, packet = [
        read('k68'+k) for k in ('field2','fit1','audit1','combine1','final1','dispute1','packet1')]
    require(fit['fields'] == audit['fields'] == combine['fields'] == pin('field2') and
            audit['fit'] == combine['fit'] == pin('fit1') and
            final['audit'] == dispute['audit'] == packet['audit'] == pin('audit1') and
            final['combine'] == dispute['combine'] == pin('combine1') and
            dispute['final'] == pin('final1') and packet['dispute'] == pin('dispute1'), 'lineage')
    for seed in (6801, 6802, 6803):
        for fold in range(4):
            item, = [r for r in fields['audit'] if (r['seed'],r['fold']) == (seed,fold)]
            require(item['risk'] == item['site'] == 0 and
                    item['test'] == [i for i in range(39) if i//3%4 == fold], 'G4 replay')
            for group in dispute['train'][f'{fold}_{seed}'].values():
                require(all(p%4 != fold for p in group['parents']), 'outer parent')
    require(final['seeds_checked'] == 3978 and max(final['maximum_replay_errors']) < 1e-6,
            'logit reconstruction')
    for stage in (audit,final,dispute):
        require(stage['extra_depth'] == 66924, 'cost')
        for arm, results in stage['scores'].items():
            for seed, z in results.items():
                i8 = audit['scores']['I8'][seed]
                delta = z['vs_I8']
                require(z['alerts'] == 345-z['missed']+z['false_free']+z['false_contact'] and
                        z['missed'] == z['static_miss']+z['dynamic_miss'] and
                        z['missed'] == i8['missed']+delta['lost']-delta['recovered'] and
                        sum(z['pair90'].values()) == 90, (arm, seed))
                for label in ('missed','false_free','false_contact'):
                    require(sum(delta[label]['parents']) == delta[label]['net'] == z[label]-i8[label],
                            (arm, seed, label))
                if arm.endswith('_positive'):
                    require(delta['lost'] == delta['cleared_free'] == delta['cleared_contact'] == 0,
                            (arm, seed))
    require(packet['queries'] == 1326 and len(packet['unchanged']) == 18 and
            packet['counts'] == dict(original=267, eligible=32, supplemental=7, warning=274),
            'unified reader')
    for mode in ('scores', 'source', 'geo', 'roll', 'sever'):
        r = dispute['scores'][mode+'_positive']['mean']
        require([r[k] for k in ('missed', 'false_free', 'false_contact', 'gap_alert')] ==
                [152, 77, 4, 0] and r['active']['joint4'] == 34 and
                r['vs_I8']['missed']['parents'] == [0,0,0,0,-3,0,0,0,-4,0,0,0,0], mode)
    print('K public receipts, policies and grouped counts verified')


if __name__ == '__main__':
    verify()

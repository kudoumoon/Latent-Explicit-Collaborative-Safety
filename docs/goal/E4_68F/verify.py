"""Verify public aggregates and their links to private receipts, without raw data."""
from pathlib import Path
import csv
from hashlib import sha256
import json
import math
import sys


def verify(root):
    def load(name):
        return json.loads((root/(name+'.json')).read_bytes())

    def restored(data, indent=None, sort=False, lf=False, compact=False):
        content = json.dumps(data, sort_keys=sort, allow_nan=False, indent=indent,
                             separators=(',', ':') if compact else None)
        return sha256((content + ('\n' if lf else '')).encode()).hexdigest()

    manifest = load('manifests')
    runs = list(csv.DictReader((root/'runs.csv').open()))
    commands = list(csv.DictReader((root/'commands.tsv').open(), delimiter='\t'))
    assert [r['task'] for r in runs] == [c['task'] for c in commands]
    assert len(runs) == len(manifest) == len(set(r['run'] for r in runs))
    for row in runs:
        task = row['task']
        m = manifest[task]
        assert row['log'] == m['log'] and row['launcher'] == m['launch.sh']
        assert row['inputs'] == m['inputs.sha256'] and row['packages'] == m['packages']
        assert row['exit'] == ('1' if task == 'f68cap1' else '0')
        assert row['start'] <= row['end'] and len(row['commit']) == 40
    prep = load('f68prep1')
    cap = load('f68cap2')
    assert cap['input'] == prep['index'] and cap['start'] == 0 and cap['end'] == 39
    assert len(cap['records']) == prep['histories'] == 39
    for key, pin in cap['records'].items():
        assert manifest['f68cap2'][key+'.json'] == pin
    assert manifest['f68prep1']['public.npz'] == prep['public']
    target = manifest['f68targ1']['targets.npz']
    local = load('f68local1')
    assert local['targets'] == target and local['public'] == prep['public']
    assert local['opportunities']['all']['pairs49'] == 164
    methods, count = {}, 0
    second = load('f68local2')
    assert local['opportunities'] == second['opportunities']
    assert len(runs) == 39
    for i in '01234':
        fit = 'f68fit'+i
        score = 'f68score'+('3' if i == '4' else i)
        tr, sc = load(fit), load(score)
        assert tr['index'] == prep['index'] and tr['public'] == sc['public'] == prep['public']
        assert tr['target'] == sc['targets'] == target
        assert tr['capture'] == (manifest['f68cap2']['done.json'] if i in '14' else None)
        assert tr['files'].items() <= manifest[fit].items()
        assert sc['private_sha256'] == manifest[score]['private.csv']
        assert restored(sc, 2, True, True) == manifest[score]['summary.json']
        traces = load(fit+'.trace')
        assert tr['epochs'] == 10 and tr['seeds'] == [6801, 6802, 6803]
        for mode in tr['modes']:
            for seed in tr['seeds']:
                for fold in range(4):
                    key = f'{mode}_{seed}_{fold}'
                    assert key+'.pt' in tr['files'] and len(traces[key]) == 10
                    assert all(len(r) == 5 and all(map(math.isfinite, r)) for r in traces[key])
                    count += 1
        for key, record in sc['methods'].items():
            if key+'.npz' not in tr['files']:
                assert i in '34'
                continue
            grid = second if i in '34' else local
            assert record['prediction'] == tr['files'][key+'.npz'] == grid['methods'][key]['prediction']
            a = record['all']
            r = a['risk']
            assert [r[k] for k in ('n','block','free','contact','missing')] == [1326,345,977,4,238]
            assert a['swap']['n'] == 90 and a['did']['n'] == 62 and a['alt']['n'] == 208
            assert a['future']['positive_actions'] == 95 and a['future']['positive'] == 5728
            assert a['local']['full']['any']['n'] == 98
            for metric in ('swap','alt','did'):
                q = a[metric]
                assert q['win']+q['loss']+q['tie'] == q['n']
                assert q['win'] == sum(z[metric]['win'] for z in record['parents'].values())
            assert math.isclose(r['brier'], sum(z['risk']['brier'] for z in
                                                 record['parents'].values())/13)
            methods[key] = record
    assert count == 168 and len(methods) == 56
    assert methods['current']['all']['swap']['tie'] == 90
    print('model brier missed swap alt selective_logit active_top4')
    for key in ('depth', 'future', 'signed', 'absolute', 'global', 'tail', 'scramble', 'anchor'):
        a = methods[key]['all']
        print(key, round(a['risk']['brier'], 5), a['risk']['missed'], a['swap']['win'],
              a['alt']['win'], a['logit']['did']['win'], a['local']['full']['active']['hit4'])
    for i, model in enumerate(('depth','future','anchor','signed','future_6801',
                               'future_6802','future_6803','sweep','sweep_depth')):
        if i in (4,5,6):
            assert load('f68look'+str(i))['sha256'][model+'.npz'] == methods[model]['prediction']
            continue
        look = load(f'f68look{i}')
        mem = load(f'f68keep{i}')
        assert look['sha256'][model+'.npz'] == methods[model]['prediction']
        assert look['sha256']['targets.npz'] == target and mem['inputs'] == look['sha256']
        assert mem['kept'] == manifest[f'f68keep{i}']['kept.csv']
        for f in ('relook_reads.csv','relook_actions.csv'):
            assert manifest[f'f68look{i}'][f] == look['sha256'][f]
        assert look['per_method']['extra_depth'] == 39*4*143*3
        for name, groups in look['methods'].items():
            m = mem['methods'][name]
            assert m['low_block'] == methods[model]['all']['risk']['missed']
            for k, n in m.items():
                assert sum(z[k] for z in mem['groups'][name].values()) == n
            for label in ('source','static','sync'):
                assert m[label] == groups['BLOCK'][label+'_shared']
                for keep in ('first','recent','replies','joint','relation'):
                    base = label+'_'+keep
                    assert m[base]+m[base+'_lost'] == m[label]
    paired = json.loads((Path(__file__).parent/'paired.json').read_bytes())
    assert paired['input_sha256'] == manifest['f68look1']['relook_actions.csv']
    weighted = load('f68look1')['methods']
    for tag in ('source', 'static', 'sync'):
        cells = paired['results'][tag]
        for arm in ('geometry', 'risk_site'):
            ref = weighted[arm]['BLOCK']
            assert sum(cells.values()) == ref[tag+'_eligible']
            assert cells['both'] + cells[arm+'_only'] == ref[tag+'_shared']
    swap = load('f68swap1')
    assert swap['private'] == manifest['f68swap1']['interventions.csv']
    assert swap['train'] == manifest['f68fit1']['done.json']
    assert len(swap['results']) == 6
    for result in swap['results'].values():
        assert result['replay_error'] < 1.e-5 and result['true']['n'] == 90
        assert result['true']['n'] == sum(x['n'] for x in result['true']['groups'].values())
        assert result['matched']['n'] == result['clear']['n']
    adapt = load('f68adapt1')
    for n in ('future','depth'):
        assert adapt['files'][n+'.npz'] == methods[n]['prediction']
    assert adapt['files']['tickets.csv'] == manifest['f68adapt1']['tickets.csv']
    for arm in adapt['policies'].values():
        assert arm['eligible'] == 95 and arm['hit'] == sum(r['hit'] for r in arm['groups'])
        assert arm['hit'] == adapt['policies']['fixed']['hit'] + arm['gain']-arm['loss']
    raw, res = load('f68min1'), load('f68res1')
    assert manifest['f68min1']['geometry.npz'] == raw['files']['geometry'] == res['files']['geometry']
    for j, m in res['files'].items():
        if j.endswith('.npz'):
            assert m == methods[j[:-4]]['prediction']
    for k, arm in zip(['future','signed','depth'], ['sweep','sweep_noaux','sweep_depth']):
        assert raw['files'][k] == methods[k]['prediction']
        assert math.isclose(methods[arm]['all']['risk']['brier'],
                            res['results'][k]['trained']['brier'], abs_tol=1.e-7)
    assert 'Ran 2118 tests' in (root/'f68test5.txt').read_text()
    print('verified', len(runs), 'run receipts and', count, 'fits')


if __name__ == '__main__':
    verify(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent/'results')

"""Verify public G receipts, physical denominators, weights and preplanned controls."""
import csv
import hashlib
import json
import math
import runpy
from pathlib import Path
import sys


def check(root):
    def load(k):
        return json.loads((root/(k+'.json')).read_bytes())

    def json_pin(value):
        raw = json.dumps(value, sort_keys=True, indent=2, allow_nan=False)+'\n'
        return hashlib.sha256(raw.encode()).hexdigest()

    manifest = load('manifests')
    with (root/'runs.csv').open() as f:
        rows = list(csv.DictReader(f))
    with (root/'commands.tsv').open() as f:
        commands = list(csv.DictReader(f, delimiter='\t'))
    assert [r['task'] for r in rows] == [c['task'] for c in commands]
    assert len({r['run'] for r in rows}) == len(rows) == len(manifest)
    assert {r['task'] for r in rows} == set(manifest)
    for r in rows:
        pins = manifest[r['task']]
        assert r['start'] <= r['end'] and len(r['commit']) == 40
        for a, b in [('log','log'), ('launcher','launch.sh'), ('inputs','inputs.sha256'),
                     ('packages','packages')]:
            assert pins[b] == r[a] and len(r[a]) == 64
    tasks = {r['task'] for r in rows if r['exit'] == '0'}
    assert {'g68links1','g68labels1','g68score1','g68score2','g68match1','g68pairs1',
            'g68fit1','g68fit2','g68control1','g68comp1','g68reply1','g68reply2',
            'g68reply3','g68motion1','g68local1','g68local2','g68test1','g68test2'} <= tasks
    prev = json.loads((Path(__file__).resolve().parents[1]/'E4_68F/results/manifests.json').read_bytes())
    link = load('g68links1')
    assert link['capture'] == prev['f68cap2']['done.json']
    assert link['public'] == prev['f68prep1']['public.npz']
    assert link['transport'] == manifest['g68links1']['transport.npz']
    physical = load('g68match1')
    assert physical['rows'] == load('g68pairs1')['rows']
    assert load('g68pairs1')['labels'] == manifest['g68pairs1']['truth.npz']
    assert sum(physical['strata'][k]['n'] for k in ('same','moved_local','moved_far')) == 19230
    labels = load('g68labels1')
    assert labels['checked_tiles'] == 39*30 and labels['shape'] == [39, 34, 1560]
    assert labels['replies'] == manifest['g68labels1']['replies.npz']
    count, methods = 0, {}
    arms = [('g68fit1','g68score1'), ('g68fit2','g68score2')]
    if 'g68score3' in tasks:
        arms.append(('g68map1','g68score3'))
    for name, score in arms:
        tr, sc = load(name), load(score)
        assert tr['capture'] == link['capture'] and tr['replies'] == labels['replies']
        assert tr['target'] == sc['targets'] == prev['f68targ1']['targets.npz']
        assert sc['public'] == link['public'] == tr['public']
        assert tr['files'].items() <= manifest[name].items()
        assert sc['private_sha256'] == manifest[score]['private.csv']
        assert json_pin(sc) == manifest[score]['summary.json']
        assert tr['seeds'] == [6801, 6802, 6803] and tr['epochs'] == 10
        trace = load(name+'.trace')
        for mode in tr['modes']:
            for seed in tr['seeds']:
                for fold in range(4):
                    k = f'{mode}_{seed}_{fold}'
                    assert k+'.pt' in tr['files'] and len(trace[k]) == 10
                    assert all(len(v) == 7 and all(map(math.isfinite, v)) for v in trace[k])
                    count += 1
        for key, record in sc['methods'].items():
            assert key not in methods and record['prediction'] == tr['files'][key+'.npz']
            a = record['all']
            r = a['risk']
            assert [r[k] for k in ('n','block','free','contact')] == [1326,345,977,4]
            assert a['local']['full']['active']['n'] == 78
            assert a['alt']['n'] == 208 and a['swap']['n'] == 90
            assert a['logit']['did']['total'] == 62 and a['future']['positive_actions'] == 95
            assert math.isclose(r['brier'], sum(b['risk']['brier'] for b in record['parents'].values())/13)
            assert sum(b['risk']['missed'] for b in record['parents'].values()) == r['missed']
            methods[key] = record
    assert count == (180 if len(arms) == 3 else 144)
    for name, key in [('g68reply1','early'), ('g68reply2','depth'), ('g68reply3','late')]:
        result = load(name)
        assert result['predictions'] == methods[key]['prediction']
        assert result['targets'] == prev['f68targ1']['targets.npz']
        assert result['files'].items() <= manifest[name].items()
        assert result['per_method']['extra_depth'] == 39*4*3*143
        v = result['methods']
        for flag in ('sync_shared','source_added','static_added','projected48_added','refuted'):
            d = result['update_vs']['fixed'][flag]
            assert d['gain']-d['loss'] == sum(d['by_parent'])
            assert v['update']['BLOCK'][flag]-v['fixed']['BLOCK'][flag] == sum(d['by_parent'])
    # With three binary histories, each nonconstant group contributes
    # exactly two ordered BLOCK versus legal comparisons.
    same = load('g68control1')['same_address']
    assert all(v['triplets'] == 13*34*1560 for v in same.values())
    assert same['hit']['different'] == 0
    assert same['refute']['different'] == 4680 and same['refute']['parent_actions'] == 55
    swaps = [v['swap']['n'] for v in methods['early']['parents'].values()]
    assert len(swaps) == 13 and all(0 < n <= 68 and n % 2 == 0 for n in swaps)
    changed = sum(n//2 for n in swaps)
    assert changed == 45 and changed*3 == 135
    assert math.isclose(load('g68motion1')['seeds']['mean']['scores']['raw']['brier'],
                        methods['early']['all']['risk']['brier'], abs_tol=1.e-7)
    assert 'Ran 2134 tests' in (root/'g68test2.txt').read_text()
    # Public copies are reserialized. Recompute the analysis and compare every
    # value, allowing only the input JSON file byte digests to change.
    repo = Path(__file__).resolve().parents[3]
    compare = runpy.run_path(str(repo/'experiments/E4_68G_relations/compare.py'))['compare']
    fdir = repo/'docs/goal/E4_68F/results'
    for idx in (1, 2):
        task = f'g68comp{idx}'
        if task not in tasks:
            continue
        raw = load(task)
        assert json_pin(raw) == manifest[task]['done.json'] or hashlib.sha256(
            json.dumps(raw, sort_keys=True, indent=2, allow_nan=False).encode()
        ).hexdigest() == manifest[task]['done.json']
        args = [fdir/'f68min1.json'] + [fdir/f'f68score{i}.json' for i in range(4)]
        args.extend(root/f'g68score{i}.json' for i in range(1, 2+idx))
        rebuilt = compare(*args)
        for saved, derived in zip(raw['inputs'], rebuilt['inputs'], strict=True):
            saved.pop('sha256')
            derived.pop('sha256')
        assert rebuilt == raw, task
    print(f'Verified {len(tasks)}/{len(rows)} successful receipts and {count} scored risk fits')


if __name__ == '__main__':
    check(Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).parent/'results')

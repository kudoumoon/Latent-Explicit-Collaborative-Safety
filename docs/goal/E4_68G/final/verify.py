"""Read-only G4–G9 public checks. Private weights, arrays and rows are hash references only."""
import csv
from hashlib import sha256
import json
import math
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory


HERE = Path(__file__).resolve().parent
SEEDS = [6801, 6802, 6803]
SURFACE = ['surface', 'depth', 'links', 'broadcast', 'single']
MAPPED = ['learned', 'geolink', 'placed']
POLICIES = {'geometry', 'point', 'update'}
ARMS = ['hy', 'depth', 'table']


def close(a, b):
    assert math.isclose(a, b, abs_tol=1e-10), (a, b)


def macro(row, values):
    assert len(values) == 13
    close(row, sum(values) / 13)


def risk(r, prior=None):
    assert [r[k] for k in ('n', 'block', 'free', 'contact')] == [1326, 345, 977, 4]
    assert 0 <= r['brier'] <= 1 and 0 <= r['missed'] <= 345
    assert 0 <= r['false_free'] <= 977 and 0 <= r['false_contact'] <= 4
    if prior is not None:
        close(r['missed'], prior['missed'] + r['new_miss'] - r['recovered'])
        close(r['false_free'] + r['false_contact'],
              prior['false_free'] + prior['false_contact'] + r['new_false'] - r['cleared_false'])
        close(r['brier'] - prior['brier'], r['brier_change'])
    if 'swap' in r:
        macro(r['brier'], r['parents'])
        for key, total in [('alt', 208), ('swap', 90), ('did', 62)]:
            v = r[key]
            assert v['n'] == v['win'] + v['tie'] + v['loss']
            assert v.get('total', v['n']) == total


def summary(r):
    return round(r['brier'], 6), r['missed'], r['false_free'], r['false_contact']


def training(data, name, modes, width):
    tr = data[name]
    assert tr['seeds'] == SEEDS and tr['modes'] == modes and tr['epochs'] == 10
    files = tr['files']
    trace = data[name + '.trace']
    models = [f'{mode}_{seed}' for mode in modes for seed in SEEDS]
    tags = [f'{key}_{fold}' for key in models for fold in range(4)]
    if name == 'surface1':
        tags = [f'{key}_{fold}' for fold in range(4) for key in models]
    assert set(tags) == set(trace)
    for rows in trace.values():
        assert len(rows) == 10 and all(len(v) == width and min(v) >= 0 for v in rows)
    # mapped and surface_fit serialize their traces in different loop orders.
    raw = json.dumps({tag: trace[tag] for tag in tags}, allow_nan=False)
    assert sha256(raw.encode()).hexdigest() == files['training.json']
    expected = {tag + '.pt' for tag in tags} | {'training.json'}
    if name == 'surface1':
        assert set(tr['mass_error']) == set(tags)
        assert max(tr['mass_error'].values()) == tr['max_mass_error'] < 1e-5
        expected.update(f'blind_{key}.npz' for key in models)
        seal = dict(files={k: files[k] for k in expected}, public=tr['public'],
                    target=tr['target'], mapper=tr['mapper'])
        raw = json.dumps(seal, sort_keys=True, indent=2)
        assert sha256(raw.encode()).hexdigest() == files['prequery.json']
        expected.add('prequery.json')
    assert expected | {key + '.npz' for key in models + modes} == set(files)


def mapping(data):
    alignment = data['align1']
    assert set(alignment['files']) == {f'{k}_{i}.pt' for k in ('hy', 'geo') for i in range(4)}
    for k, first in [('hy', 10170), ('geo', 9080), ('nearest', 7858)]:
        arm = alignment['results'][k]
        assert len(arm['parents']) == 13 and len(arm['folds']) == 4
        for fold in arm['folds']:
            assert len(fold['loss']) == (0 if k == 'nearest' else 12)
            assert fold['train']['all']['n'] + fold['test']['all']['n'] == 19230
        for label in ('all', 'near', 'far', 'same'):
            for field in ('n', 'first', 'four'):
                assert arm['oof'][label][field] == sum(x[label][field] for x in arm['parents']) == sum(
                    f['test'][label][field] for f in arm['folds'])
        assert arm['oof']['all']['first'] == first and arm['oof']['all']['n'] == 19230
    training(data, 'map1', MAPPED, 7)
    results = {}
    for i, name, modes in [(3, 'map1', MAPPED), (4, 'frozen1', ['reset', 'georeset'])]:
        score = data[f'score{i}']['methods']
        local = data[f'local{i}']['methods']
        assert set(score) == set(modes) | {f'{x}_{s}' for x in modes for s in SEEDS}
        assert set(local) == set(score) | {'geometry'}
        for key, entry in score.items():
            assert entry['prediction'] == local[key]['prediction'] == data[name]['files'][key+'.npz']
            a = entry['all']
            r = a['risk']
            risk(r)
            parents = [p['risk'] for p in entry['parents'].values()]
            macro(r['brier'], [p['brier'] for p in parents])
            for field in ('n', 'block', 'free', 'contact', 'missed', 'false_free', 'false_contact'):
                assert r[field] == sum(p[field] for p in parents)
            assert a['local']['full']['active']['n'] == 78 and a['future']['positive_actions'] == 95
            assert (a['alt']['n'], a['swap']['n'], a['logit']['did']['total']) == (208, 90, 62)
            for label, n in [('disjoint', 120), ('equal_alt', 0), ('spatial', 82)]:
                assert local[key]['all'][label]['n'] == n
            results[key] = summary(r) + (a['swap']['win'], a['local']['full']['active']['hit4'])
    assert results['learned'] == (0.147862, 175, 80, 4, 66, 40)
    assert results['reset'] == (0.150386, 171, 89, 4, 57, 33)
    assert results['geolink'] == (0.148809, 173, 81, 4, 52, 36)
    assert results['georeset'] == (0.150113, 171, 88, 4, 52, 36)
    for i, mode in enumerate(MAPPED, 4):
        reply = data[f'reply{i}']
        assert reply['predictions'] == data['map1']['files'][mode+'.npz']
        assert reply['per_method'] == dict(extra_depth=66924, retained=78, tickets=156)
        for field in ('sync_shared', 'source_added', 'static_added', 'projected48_added', 'refuted'):
            delta = reply['update_vs']['fixed'][field]
            assert delta['gain'] - delta['loss'] == sum(delta['by_parent']) == (
                reply['methods']['update']['BLOCK'][field] - reply['methods']['fixed']['BLOCK'][field])


def interventions(data):
    for name, modes in [('swap1', ['early', 'late', 'separate', 'unbound']),
                        ('frozen1', MAPPED + ['reset', 'georeset'])]:
        rows = data[name]['results']
        assert set(rows) == {f'{mode}_{seed}' for mode in modes for seed in SEEDS}
        for v in rows.values():
            assert max(v['replay_error'], v['decomposition_error']) < 1e-5
            if name == 'frozen1':
                assert v['full_replay'] == 0 and v['background_delta'] < 1e-6
            for k in ('true', 'shifted', 'nominated', 'matched', 'clear'):
                row = v[k]
                assert row['n'] == (89 if k in ('matched', 'clear') else 90)
                for field in ('n', 'positive'):
                    assert row[field] == sum(x[field] for x in row['groups'].values())
            assert v['matched_vs_clear']['selectivity']['n'] == 61
            assert v['true_vs_shifted']['selectivity']['n'] == 62
    for mode, expected in [('early', [25, 29, 28]), ('learned', [33, 28, 34]), ('reset', [32, 31, 33])]:
        rows = data['swap1' if mode == 'early' else 'frozen1']['results']
        assert [rows[f'{mode}_{s}']['matched_vs_clear']['selectivity']['positive'] for s in SEEDS] == expected
    edit = data['edit1']
    assert edit['interventions'] == 3 * 2 * (90 + 90 + 89 + 89) and edit['restore_rows'] == 4 * 1326
    for mode, expected in [('raw', [44, 48, 39]), ('motion', [48, 44, 42])]:
        for s, positive in zip(SEEDS, expected, strict=True):
            v = edit['results'][f'surface_{s}']
            assert v['prediction'] == data['surface1']['files'][f'surface_{s}.npz']
            assert max(v['replay'].values()) < 1e-5
            row = v[mode]['matched_vs_clear']['selectivity']
            assert row['positive'] == positive
            assert sum(row['counts'].values()) == row['n'] == 61 == positive + row['negative'] + row['tie']
            assert len(row['parents']) == 12
            close(row['macro'], sum(row['parents'].values()) / 12)


def replies(data, pins):
    like = data['like1']
    tags = {f'{a}_{s}_{i}' for a in ('hy', 'depth') for s in SEEDS for i in range(4)}
    assert set(like['traces']) == tags
    assert set(like['files']) == {k + '.pt' for k in tags} | {k + '.npz' for k in ARMS}
    for v in like['traces'].values():
        assert len(v['losses']) == 30 and min(v['losses']) >= 0 and v['drift'] < 1e-5
    for key, n in [('hit', 0), ('reply', 46), ('reply_with_gap', 48), ('uniform', 16)]:
        v = data['atlas1']['support'][key]
        assert v['groups'] == 13*34 and v['unlike_pairs'] == 90
        assert sum(v['group_bins']) == v['flipped'] == 45
        assert v['different_pairs'] == n == v['group_bins'][1] + 2*v['group_bins'][2]
    cross = data['cross1']
    prior = cross['before']
    assert summary(prior) == (0.149572, 175, 73, 4)
    assert cross['likelihood'] == pins['like1']['done.json']
    for i, arm in enumerate(ARMS, 1):
        bank, post, paid = (data[k+str(i)] for k in ('bank', 'post', 'paid'))
        assert bank['arm'] == arm
        assert bank['purchase'] == paid['purchase'] == cross['purchases'][arm] == pins[f'post{i}']['done.json']
        for item in (bank, post, paid):
            assert item['predictions'] == cross['predictions'][arm] == like['files'][arm+'.npz']
        budget = bank['per_method']
        assert budget == post['per_method'] and budget['tickets'] == 156
        assert budget['action_matches'] == 1326*4 and budget['extra_depth'] == 156*143*3
        for policy in ('geometry', 'value'):
            pool = cross['results']['geometry' if policy == 'geometry' else arm][arm]
            stored = bank['methods'][policy]
            assert set(stored) == {'four', 'first', 'recent', 'replies', 'relation', 'joint',
                                   'gap_joint', 'gap_replies'}
            for strategy in stored.values():
                for rights in ('shared', 'trigger'):
                    item = strategy[rights]
                    risk(item['risk'], prior)
                    macro(item['risk']['brier_change'], item['risk']['parent_brier_change'])
                    assert item['BLOCK']['sync_eligible'] == 95
            for choice in ('one_of_four', 'first'):
                updates = post['methods'][policy][choice]['updates']
                for r in updates.values():
                    risk(r, prior)
                    macro(r['brier'], [p['brier'] for p in r['parents']])
                x = pool['chosen' if choice == 'one_of_four' else 'first']
                assert summary(x) == summary(updates['posterior'])
                close(updates['posterior']['brier'], x['brier'])
                if choice == 'one_of_four':
                    close(x['brier'], stored['four']['shared']['risk']['brier'])
                paired = paid['results'][policy][choice]
                all_pairs = paired['all']
                assert all_pairs['triples'] == 45 and len(paired['parents']) == 13
                assert sum(v['n'] for v in all_pairs['cells'].values()) == all_pairs['pairs'] == 90
                for field in ('prior', 'posterior'):
                    assert all_pairs[field]['brier_n'] == 135
                for field in ('prior', 'posterior', 'net', 'real', 'swapped'):
                    for k in ('win', 'tie', 'loss'):
                        assert all_pairs[field][k] == sum(p[field][k] for p in paired['parents'])
    for pool, expected in [('hy', [0.152742, 0.153153, 0.152118]),
                           ('depth', [0.147110, 0.146646, 0.147197])]:
        rows = [cross['results'][pool][k]['assigned'] for k in ARMS]
        assert [round(r['brier'], 6) for r in rows] == expected
        for r in rows:
            risk(r)
            macro(r['brier'], r['parents']['brier'])
            close(r['gain'], prior['brier'] - r['brier'])
    paid = data['paid1']['results']['geometry']
    assert paid['first']['all']['cells']['same_address_diff_code']['net']['loss'] == 7
    assert paid['one_of_four']['all']['posterior']['win'] == 70
    geo = data['bank1']['methods']['geometry']
    assert geo['four']['trigger']['BLOCK']['sync_hit'] == 21
    assert geo['four']['shared']['BLOCK']['sync_designated'] == 47
    assert [geo['four'][k]['risk']['missed'] for k in ('trigger', 'shared')] == [174, 178]
    for k, values in {'four': (65, 6, 35), 'first': (51, 6, 25), 'recent': (30, 0, 10),
                      'replies': (52, 6, 25), 'relation': (53, 6, 24), 'joint': (55, 2, 25),
                      'gap_joint': (52, 6, 26), 'gap_replies': (52, 6, 26)}.items():
        v = geo[k]['shared']['BLOCK']
        assert (v['sync_hit'], v['static_hit'], v['source_hit']) == values


def points(data):
    obs, support, point = (data[k] for k in ('observe1', 'support1', 'point1'))
    assert obs['tickets'] == data['reply4']['files']['tickets.csv']
    assert obs['extra_depth_offline'] == 39*1560*143*3 and obs['history_support'] == [1560]*39
    assert set(obs['policies']) == POLICIES
    assert set(obs['files']) == {f'obs_{i:02d}.npz' for i in range(39)} | {f'paid_{k}.npz' for k in POLICIES}
    for v in obs['policies'].values():
        assert v == dict(missing=0, partial=0, samples=66924, tickets=156)
    counts = support['counts']
    assert point['counts'].items() <= counts.items()
    assert [p['parent'] for p in support['parents']] == list(range(13))
    for k, v in counts.items():
        assert v == sum(x[k] for x in support['parents'])
    assert [counts[k] for k in ('points', 'patches', 'other_center_points', 'center_pixels',
                                'changes', 'with_active_center')] == [5829, 1611, 504, 2, 90, 90]
    assert set(point['methods']) == set(SURFACE) | {f'{k}_{s}' for k in SURFACE for s in SEEDS}
    for name, n in [('delta', 5829*3*34), ('double', 5829*3*16)]:
        zero = point['zero'][name]
        assert zero['n'] == n == zero['ambiguous'] + zero['sign_n']
        macro(zero['mae_mm'], zero['parent_mm'])
        for i, parent in enumerate(support['parents']):
            close(parent[name]['zero_mae_mm'], zero['parent_mm'][i])
        for key_name, method in point['methods'].items():
            for key in ('center', 'measured', 'pixel'):
                row = method[key][name]
                if key_name in SURFACE:
                    macro(row['mae_mm'], row['parent_mm'])
                assert row['correct'] + row['wrong'] + row['ties'] == zero['sign_n']
                if key_name in SURFACE:
                    assert row['correct'] == sum(row['parent_correct'])
    assert round(point['zero']['double']['mae_mm'], 3) == 79.257
    assert [round(point['methods'][k]['center']['double']['mae_mm'], 3) for k in SURFACE] == [
        79.265, 78.098, 79.515, 79.240, 79.576]


def surface(data):
    training(data, 'surface1', SURFACE, 5)
    points(data)
    score, access, bounds, norm = (data[k] for k in ('risk1', 'access1', 'bound1', 'normalize1'))
    assert access['geometry_exact'] and access['max_mass_error'] < 1e-5
    assert set(access['policies']) == set(norm['policies']) == POLICIES
    assert score['counts'] == access['policies']['geometry']['counts']
    assert bounds['candidates'] == 1326 and bounds['slack'] == 1e-5
    seeds = set(map(str, SEEDS))
    assert set(bounds['seeds']) == seeds
    for table in [bounds['mean'], *bounds['seeds'].values()]:
        assert set(table) == POLICIES | {'any_four'}
        for v in table.values():
            assert v['max_drift'] < bounds['slack']
            assert v['missed'] == v['could_recover'] + v['unreachable_misses']
            assert v['false'] == v['could_clear'] + v['unreachable_false']
    assert [bounds['mean'][k]['possible_changes'] for k in ('geometry', 'point', 'update', 'any_four')] == [9, 10, 9, 12]
    for mode in SURFACE:
        rows = score['methods'][mode]
        assert set(rows) == seeds | {'mean'}
        assert rows['mean'] == access['policies']['geometry']['methods'][mode]['mean']
        for record in rows.values():
            for v in record['scores'].values():
                risk(v, record['scores']['risk'])
    baseline = score['methods']['surface']['mean']['scores']['risk']
    assert summary(baseline) == (0.154971, 181, 78, 1)
    for policy, block in access['policies'].items():
        assert block['histories'] == 39 and block['tickets'] == 156 and block['noncenter_depths'] == 66924
        assert len(block['path']) == 4
        for step in block['path']:
            assert all(step[k] == 0 for k in ('new_false', 'cleared_false', 'recovered', 'new_miss'))
        for method in block['methods'].values():
            rows = method['mean']['scores']
            for r in rows.values():
                risk(r, rows['risk'])
        normalized = norm['policies'][policy]
        assert set(normalized['seeds']) == seeds
        table = normalized['mean']
        assert len(table) == 9 and summary(table['risk']['total']) == summary(baseline)
        close(table['global_measured']['total']['brier'], block['path'][-1]['brier'])
        for values in normalized['seeds'].values():
            assert set(values) == set(table) and all(len(v) == 8 for v in values.values())
        for k, v in table.items():
            risk(v['total'], table['risk']['total'])
            strata = v['conditional']
            for field in ('n', 'free', 'contact', 'block', 'missed', 'false_free', 'false_contact'):
                assert sum(strata[key][field] for key in ('old_hint', 'new_hint', 'no_hint') if strata[key]['n']) == v['total'][field]
            if k.endswith('_measured'):
                risk(v['vs_center'], table[k.replace('measured', 'center')]['total'])
    geo = norm['policies']['geometry']['mean']
    assert summary(geo['local_measured']['total']) == (0.154768, 184, 77, 1)
    assert summary(geo['local_center']['total']) == (0.154729, 184, 77, 1)


def cases(data, pins):
    report = data['cases1']
    assert report['cases'] == 1326
    assert [report[k] for k in ('active_all', 'active_taps', 'located')] == [79, 78, 40]
    for field, src in [('bound', 'bound1'), ('local', 'normalize1'), ('depth', 'post2'),
                       ('access', 'access1')]:
        assert report[field] == pins[src]['done.json']
    assert report['early'] == pins['fit1']['early.npz']
    assert report['mapped'] == pins['map1']['learned.npz']
    assert set(report['files']) == {'actions.csv', 'pairs.csv'}
    mapped = data['score3']['methods']['learned']['all']
    norm = data['normalize1']['policies']['geometry']['mean']
    assert mapped['local']['full']['active']['hit4'] == report['located']
    for kind, field, n in [('history', 'swap', 90), ('action', 'alt', 208)]:
        counts = report['pairs'][kind]
        assert counts['all']['n'] == n
        assert counts['all']['wins']['mapped'] == mapped[field]['win']
        for dst, src in [('real', 'global_measured'), ('proxy', 'local_center'),
                         ('local', 'local_measured'), ('before', 'risk')]:
            assert counts['all']['wins'][dst] == norm[src]['total'][field]['win']
        assert counts['located']['n'] <= n
        for group in counts.values():
            for k, v in group['wins'].items():
                assert 0 <= v <= v + group['ties'][k] <= group['n']
    groups = report['geometry']
    for group in groups.values():
        assert 0 <= group['fixed_possible'] <= group['any_possible'] <= group['missed']
        for model in ('full', 'mapped', 'local'):
            for row in group[model].values():
                assert row['after'] == row['before'] + row['raised'] - row['cleared']
                assert 0 <= row['after'] <= row['total']
    extra = groups['paid_only']
    assert [extra['full'][k]['total'] for k in ('block', 'free', 'contact')] == [5, 4, 0]
    assert extra['mapped']['block']['after'] == 4 and extra['mapped']['free']['after'] == 0
    assert extra['missed'] == 5 and extra['any_possible'] == 0
    assert groups['active_hit']['missed'] == 15 and groups['active_hit']['any_possible'] == 0
    assert groups['no_direct_danger']['full']['block']['before'] == 86
    for src, key in [('full', 'global_measured'), ('local', 'local_measured')]:
        for group, index in [('paid_only', 'new_hint'), ('no_center', 'no_center')]:
            r = norm[key]['conditional'][index]
            cell = groups[group][src]
            assert cell['block']['total'] - cell['block']['after'] == r['missed']
            assert cell['free']['after'] == r['false_free']
            assert cell['contact']['after'] == r['false_contact']
    for addr in ('geometry', 'any_four'):
        entry = data['bound1']['mean'][addr]
        assert entry['could_recover'] == groups['all'][
            'fixed_possible' if addr == 'geometry' else 'any_possible']
        assert entry['could_clear'] == (0 if addr == 'geometry' else 1)
    post = data['post2']['methods']['value']['one_of_four']['updates']['posterior']
    code = report['depth_post']
    assert set(code) == set('0123')
    assert sum(r['block']['raised'] for r in code.values()) == post['recovered'] == 1
    assert sum(r['block']['cleared'] for r in code.values()) == post['new_miss'] == 3
    assert code['0']['block']['cleared'] == 3 and code['1']['block']['raised'] == 1
    for kind in ('block', 'contact', 'free'):
        assert sum(r[kind]['total'] for r in code.values()) == post[kind]
    assert sum(r['free']['cleared'] + r['contact']['cleared'] for r in code.values()) == 5
    assert code['2']['free']['cleared'] == 4
    print('G case partitions checked for 1,326 requests, 208 action and 90 history contrasts.')


def verify(root):
    with (root/'runs.csv').open() as f:
        success = {r['task'][3:] for r in csv.DictReader(f) if r['exit'] == '0'}
    pins = {k[3:]: v for k, v in json.loads((root/'manifests.json').read_bytes()).items()}
    required = set(('swap1 align1 map1 like1 score3 score4 local3 local4 comp2 reply4 reply5 reply6 '
                    'post1 post2 post3 atlas1 paid1 paid2 paid3 cross1 bank1 bank2 bank3 frozen1 '
                    'observe1 support1 surface1 point1 edit1 risk1 access1 bound1 normalize1 cases1').split())
    assert required <= success, required - success
    data = {p.stem[3:]: json.loads(p.read_bytes()) for p in root.glob('g68*.json')}
    assert {'test3', 'test4'} <= success
    assert len(success) == len(pins)
    assert 'Ran 2236 tests' in (root/'g68test4.txt').read_text()
    for k in ('test3', 'test4'):
        if k in success:
            text = (root/f'g68{k}.txt').read_text()
            assert 'Ran ' in text and text.rstrip().endswith('OK')
    labels, fit = data['labels1'], data['fit1']
    common = dict(order=labels['order'], pin=labels['pin'], replies=labels['replies'],
                  public=fit['public'], capture=fit['capture'], target=fit['target'],
                  targets=fit['target'], prior=fit['files']['early.npz'], threshold=0.5,
                  mapper=pins['align1']['done.json'], service=pins['observe1']['done.json'],
                  trained=pins['surface1']['done.json'], access=pins['access1']['done.json'],
                  location=pins['map1']['learned.npz'])
    for name in required:
        item = data[name]
        json.dumps(item, allow_nan=False)
        for key in common.keys() & item.keys():
            assert item[key] == common[key], (name, key)
        if 'files' in item:
            assert item['files'].items() <= pins[name].items()
        if name in ('score3', 'score4', 'local3', 'local4'):
            raw = json.dumps(item, sort_keys=True, indent=2) + '\n'
            filename = 'summary.json' if name.startswith('score') else 'done.json'
            assert sha256(raw.encode()).hexdigest() == pins[name][filename]
    assert data['align1']['truth'] == pins['pairs1']['truth.npz']
    assert data['map1']['transport'] == common['mapper']
    assert data['edit1']['prequery'] == pins['surface1']['prequery.json']
    assert data['score4']['private_sha256'] == pins['score4']['private.csv']
    assert data['swap1']['private'] == pins['swap1']['interventions.csv']
    for child, parent in [('swap1', 'fit1'), ('like1', 'fit1'), ('frozen1', 'map1'), ('edit1', 'surface1')]:
        assert data[child]['train'] == pins[parent]['done.json']
    mapping(data)
    interventions(data)
    replies(data, pins)
    surface(data)
    cases(data, pins)
    print('G4–G9 aggregate checks passed, including 8 alignment, 36 mapped, 24 likelihood '
          'and 60 surface fits. Private files were not opened.')


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Python assertions required')
    with TemporaryDirectory() as tmp:
        merged = Path(tmp)/'merged'
        runpy.run_path(str(HERE/'archive.py'))['materialize'](merged)
        verify(merged)

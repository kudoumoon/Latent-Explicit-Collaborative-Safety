"""Read-only replay audit for the authorized backup. No case identifiers are printed.

Usage: python3 -I -B check_private.py PATH_TO_BACKUP [--all]
The default checks the case tables and their input hashes. --all also hashes
every backed-up artifact, including the large training weights.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

PUBLIC = Path(__file__).resolve().parent / 'results'


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(2**20), b''):
            h.update(chunk)
    return h.hexdigest()


def rows(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def load(name):
    return json.loads((PUBLIC / f'{name}.json').read_bytes())


def verify_archive(backup, everything):
    manifests = load('manifests')
    records = rows(PUBLIC / 'runs.csv')
    assert len(records) == len(manifests)
    checked = 0
    for record in records:
        key = record['task']
        assert Path(key).name == key and key.startswith('g68')
        directory = backup / key
        manifest = directory / 'manifest.sha256'
        assert digest(manifest) == record['manifest']
        filemap = {line.split(None, 1)[1]: line.split()[0] for line in manifest.read_text().splitlines()}
        assert filemap == manifests[key]
        for name, pin in filemap.items():
            assert Path(name).name == name and name not in ('.', '..')
            if everything or key == 'g68cases1':
                assert digest(directory / 'files' / name) == pin, (key, name)
                checked += 1
        files = directory / 'files'
        assert (files / 'exit').read_text().strip() == record['exit'] == '0'
        assert (files / 'commit').read_text().strip() == record['commit']
    print(f'Verified {len(records)} manifest identities and {checked} file contents.', flush=True)


def check_cases(directory):
    a, b = rows(directory/'actions.csv'), rows(directory/'pairs.csv')
    report = load('g68cases1')
    assert len(a) == report['cases'] == 1326 and len(b) == 298
    table = {(int(r['h']), int(r['d'])): r for r in a}
    assert list(table) == [(h, d) for h in range(39) for d in range(34)]
    for r in a:
        assert r['before'] == r['prefix0'] and r['real'] == r['prefix4']
        assert all((float(r['before']) >= .5) == (float(r['prefix'+str(i)]) >= .5) for i in range(5))
        assert 0 <= float(r['upper']) <= float(r['relaxed']) + 1e-5
        assert (float(r['local']) >= .5) == (float(r['proxy']) >= .5)
    assert sum(r['kind'] == '1' for r in a) == report['active_all']
    assert sum(r['kind'] == r['available'] == '1' for r in a) == report['active_taps']
    assert sum(r['kind'] == '1' and int(r['rank']) > 0 for r in a) == report['located']
    assert len({tuple(r[k] for k in ('kind', 'h', 'd', 'j', 'e')) for r in b}) == len(b)
    for r in b:
        i, j = (int(r['h']), int(r['d'])), (int(r['j']), int(r['e']))
        left, right = table[i], table[j]
        assert left['danger'] == '1' and right['danger'] == '0'
        assert i[0]//3 == j[0]//3
        assert (i[0] == j[0]) == (r['kind'] == 'action')
        assert (i[1] == j[1]) == (r['kind'] == 'history')
        assert int(r['located']) == int(left['kind'] == '1' and int(left['rank']) > 0)
        for key in report['pairs'][r['kind']]['all']['wins']:
            assert float(r[key]) == float(left[key])-float(right[key])
    for kind, blocks in report['pairs'].items():
        for name, values in blocks.items():
            part = [r for r in b if r['kind'] == kind and (name == 'all' or int(r['located']))]
            assert len(part) == values['n']
            for k, n in values['wins'].items():
                assert sum(float(r[k]) > 0 for r in part) == n
                assert sum(float(r[k]) == 0 for r in part) == values['ties'][k]
    for key, group in report['geometry'].items():
        def include(r):
            return {'paid_only': r['center'] == '0' and int(r['extra_rank']) > 0,
                    'no_center': r['center'] == '0', 'all': True,
                    'active_hit': r['kind'] == '1' and int(r['rank']) > 0,
                    'no_direct_danger': r['danger'] == '1' and r['kind'] == '0'}[key]
        part = [r for r in a if include(r)]
        missed = [r for r in part if r['danger'] == '1' and float(r['before']) < .5]
        assert len(missed) == group['missed']
        for col, field in [('upper', 'fixed_possible'), ('relaxed', 'any_possible')]:
            assert sum(float(r[col]) >= .5-1e-5 for r in missed) == group[field]
        for variant, col in [('mapped', 'mapped'), ('full', 'real'), ('local', 'local')]:
            verify_transitions(part, group[variant], 'before', col)
    for code, groups in report['depth_post'].items():
        verify_transitions([r for r in a if int(float(r['code'])) == int(code)], groups, 'early', 'updated')
    print(f'Checked {len(a)} actions, {len(b)} contrasts and all four reply classes.')


def verify_transitions(part, groups, before, after):
    for label, totals in groups.items():
        flags = [(float(r[before]) >= .5, float(r[after]) >= .5) for r in part
                 if ('block' if int(r['danger']) else 'contact' if int(r['contact']) else 'free') == label]
        assert totals == dict(total=len(flags), before=sum(a for a, _ in flags),
                              after=sum(b for _, b in flags),
                              raised=flags.count((False, True)), cleared=flags.count((True, False)))


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Python assertions required')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('backup', type=Path)
    parser.add_argument('--all', action='store_true')
    args = parser.parse_args()
    verify_archive(args.backup, args.all)
    check_cases(args.backup/'g68cases1'/'files')

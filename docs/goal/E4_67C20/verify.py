"""Public integrity, denominators and consistency. No access to server-side records."""
import csv
import hashlib
import json
from pathlib import Path

BASE = Path(__file__).resolve().parent


def read(name):
    return json.loads((BASE/(name+'.json')).read_bytes())


def check():
    if not __debug__:
        raise RuntimeError("Enable Python assertions")
    for line in (BASE/'public.sha256').read_text().splitlines():
        pin, name = line.split('  ', 1)
        assert hashlib.sha256((BASE/name).read_bytes()).hexdigest() == pin, name
    runs = list(csv.DictReader((BASE/'runs.csv').read_text().splitlines()))
    assert len(runs) == len({r['run'] for r in runs}) == 7
    assert [r['task'] for r in runs if int(r['exit']) != 0] == ['co28a1', 'co28b1']
    assets = read('assets')
    a, b, c, d, e = [read('co28'+i) for i in ('a2', 'b2', 'c1', 'd1', 'e1')]
    for split, n, m, g, h, p in [('train', 24, 77, 61, 195, 219), ('dev', 6, 30, 21, 68, 78)]:
        z = assets[split]
        assert all(z[k] == n for k in ('f1_groups', 'stay', 'never', 'remove'))
        assert z['cf_groups'] == z['plan_receipt'] == z['reference'] == m
        f = a[split]['F1']
        assert all(f['counts'][k] == n for k in
                   ('groups', 'aligned', 'early_flip', 'late_flip', 'same', 'identical'))
        assert f['counts']['requests'] == sum(f['labels'].values()) == n*5
        assert sum(f['first_frame']['depth'].values()) == n
        assert 'F4' not in b[split]
        overall = e[split]['all']
        for k, j, expected in [('histories', 'requests', h), ('groups', 'groups', g),
                               ('pairs', 'pairs', p)]:
            assert sum(v['counts'][j] for v in b[split].values()) == overall[k] == expected
        assert sum(sum(v['labels'].values()) for v in b[split].values()) == h*34
        for family, row in b[split].items():
            counts, support = row['counts'], e[split][family]
            assert counts['pairs'] == support['pairs']
            assert counts['requests'] == support['histories']
            assert counts.get('other_groups_with_flip', 0) == support['flip']['groups']
            assert counts['other_pairs'] == 32*support['pairs']
            assert support['reverse_equal']['n'] <= support['reverse']['n'] <= support['flip']['n']
        assert overall['reverse_equal']['n'] == 0
    assert sum(v['n'] for k, v in c.items() if '/all/' in k and '/moving/' not in k) == 7790
    assert sum(v['n'] for k, v in d.items() if k.startswith('all/')) == 212
    for v in c.values():
        assert sum(v.get(k, 0) for k in ('NA', 'UNKNOWN', 'REJECT', 'PASS')) == v['n']
    for label in ('BLOCK', 'FREE', 'CONTACT'):
        row = c['diverse/all/moving/'+label]
        assert row['n'] == sum(v['labels'].get(label, 0) for v in b['dev'].values()) - (
            68 if label == 'FREE' else 0)
    print('C20 public files and counts OK')


if __name__ == '__main__':
    check()

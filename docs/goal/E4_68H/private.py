"""Local authorization required. Recount human-readable receipts without any training code.

Run from an archive containing backup/<job>/files/ and the matching manifest.
Only aggregate numbers and anonymous group IDs should leave this workspace.
"""
import argparse
import csv
from hashlib import sha256
import json
from math import isclose
from pathlib import Path


def digest(path):
    with path.open('rb') as stream:
        h = sha256()
        for block in iter(lambda: stream.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def recount(folder, public=None, everything=False):
    def load(name):
        root = folder/name
        data = root/'files'
        manifest = root/'manifest.sha256'
        lines = {k: d for d, k in (s.split(maxsplit=1) for s in manifest.read_text().splitlines())}
        if public is not None:
            assert lines == public[name]
        for k in lines:
            assert Path(k).name == k
            if everything or k in ('done.json', 'interventions.csv', 'restore.csv',
                                   'events.csv', 'selection.csv', 'actions.csv', 'requests.csv', 'exit'):
                assert digest(data/k) == lines[k], (name, k)
        assert int((data/'exit').read_text()) == 0
        return data, json.loads((data/'done.json').read_text())

    def records(data, name):
        with (data/name).open(newline='') as fp:
            return list(csv.DictReader(fp))

    ed, e = load('h68edit1')
    assert len(records(ed, 'restore.csv')) == e['restore_rows'] == 5304
    assert len(records(ed, 'interventions.csv')) == e['interventions'] == 2148
    sc, sig = load('h68scope1')
    rp, report = load('h68replay1')
    ledger = records(sc, 'events.csv')
    actions = records(rp, 'actions.csv')
    assert len(ledger) == 2652 and len(actions) == 1326
    assert all((int(row['h']), int(row['d'])) == divmod(i, 34) for i, row in enumerate(actions))
    assert len({(r['policy'], r['h'], r['d']) for r in ledger}) == 2652
    for i, row in enumerate(ledger):
        base = actions[i % 1326]
        policy = row['policy']
        assert policy == ('point' if i >= 1326 else 'geometry')
        for k in ('h', 'd', 'center', 'prior', 'contact', 'hit', 'refute', 'drop', 'sync', 'danger'):
            other = dict(danger='y').get(k, k)
            if k in ('hit', 'refute', 'drop', 'sync'):
                other = policy+'_'+k
            assert float(base[other]) == float(row[k]), (k, i)
    for k, item in sig['results'].items():
        assert item['physical'] == report['pools'][k]['physical']
        for key in ('shared', 'trigger', 'retain', 'uncovered_four'):
            assert item['budget'][key] == report['pools'][k]['budget'][key]
    labels = [bool(float(a['y'])) for a in actions]
    touch = [bool(float(a['contact'])) for a in actions]
    assert sum(labels) == 345 and sum(touch) == 4
    for arm, result in report['models'].items():
        for name in ('before', 'local', 'first', 'second', 'add', 'withdraw', 'blanket'):
            p = [float(a[arm+'_'+name]) for a in actions]
            assert all(0 <= v <= 1 for v in p)
            row = result['stages'][name]
            assert sum(y and v < .5 for y, v in zip(labels, p)) == row['missed']
            assert sum(not t and not y and v >= .5 for t, y, v in zip(touch, labels, p)) == row['false_free']
            assert sum(t and v >= .5 for t, v in zip(touch, p)) == row['false_contact']
            assert isclose(sum((y-v)**2 for y, v in zip(labels, p))/1326, row['brier'], abs_tol=1e-12)
        for a in actions:
            pre, post = [float(a[arm+'_'+k]) for k in ('before', 'local')]
            if post < pre:
                assert int(float(a['geometry_drop']))
            assert float(a[arm+'_withdraw']) <= post <= float(a[arm+'_add'])
    se, choice = load('h68second1')
    rows = records(se, 'selection.csv')
    assert len(rows) == 78
    for policy, pool in choice['pools'].items():
        subset = [a for a in rows if a['policy'] == policy]
        assert [int(a['h']) for a in subset] == list(range(39))
        for arm, item in pool['two'].items():
            assert sum(int(a[arm+'_sync']) for a in subset) == item['sync']
            for x in subset:
                assert 0 < int(x[arm+'_index']) <= 3
                assert int(x['one']) <= int(x[arm+'_sync']) <= int(x['oracle_sync']) <= int(x['all_hits'])
    sd, selected = load('h68selected1')
    req = records(sd, 'requests.csv')
    assert len(req) == 2652
    for policy, pool in selected['pools'].items():
        subset = [a for a in req if a['policy'] == policy]
        assert len(subset) == 1326 and all((int(r['h']), int(r['d'])) == divmod(j, 34)
                                           for j, r in enumerate(subset))
        for key, val in pool['selected'].items():
            assert all(1 <= int(r[key]) <= 3 and r['hit_'+key] in ('0', '1') for r in subset)
            assert sum(int(r['hit_'+key]) for r in subset) == val['sync']
            assert sum(r['reply'] != r[key] for r in subset) == val['switched']
            assert sum(int(r['hit_reply']) > int(r['hit_'+key]) for r in subset) == val['reply_minus']['gain']
            assert sum(int(r['hit_reply']) < int(r['hit_'+key]) for r in subset) == val['reply_minus']['loss']
    # Recompute all crossing cases without selecting one side of an error tradeoff.
    def crosses(row, key):
        return (float(row[key+'_before']) >= .5) != (float(row[key+'_local']) >= .5)
    flips = [a for a in actions if crosses(a, 'relation')]
    assert all(crosses(a, 'relation') == crosses(a, 'swap') for a in actions)
    assert all(float(a['prior']) >= .5 for a in flips)
    assert {(int(a['h']), int(a['d'])) for a in flips} == {(33,10), (33,29), (34,10), (34,29)}
    assert all(float(a['relation_local']) == float(a['relation_first']) for a in flips)
    return dict(requests=len(req), crossings=len(flips), interventions=2148, restore=5304, scope=len(ledger), warnings=len(actions),
                selections=len(rows), independent_models=len(report['models']))


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('Assertions must be enabled')
    parser = argparse.ArgumentParser()
    parser.add_argument('folder', type=Path)
    parser.add_argument('--all', action='store_true')
    parser.add_argument('--public', type=Path)
    opt = parser.parse_args()
    lock = json.loads(opt.public.read_bytes()) if opt.public else None
    print(json.dumps(recount(opt.folder, lock, opt.all)))

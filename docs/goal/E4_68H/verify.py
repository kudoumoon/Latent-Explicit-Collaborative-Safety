"""Verify public aggregates. Run at repository root with assertions enabled."""
import csv
from hashlib import sha256
import json
from math import isclose, isfinite
from pathlib import Path
import re
import subprocess
import sys


HERE = Path(__file__).resolve().parent
ARCHIVE = HERE/'results'
SEEDS = [6801, 6802, 6803]


def decode(name):
    return json.loads((ARCHIVE/(name+'.json')).read_text())


def close(x, y):
    assert isclose(x, y, abs_tol=1.e-10), (x, y)


def warning(r, prior=None):
    assert [r[k] for k in ('n', 'block', 'free', 'contact')] == [1326, 345, 977, 4]
    assert 0 <= r['brier'] <= 1 and 0 <= r['missed'] <= 345
    assert 0 <= r['false_free'] <= 977 and 0 <= r['false_contact'] <= 4
    if prior:
        assert r['missed'] == prior['missed'] + r['new_miss'] - r['recovered']
        assert r['false_free'] + r['false_contact'] == (prior['false_free'] + prior['false_contact']
                + r['new_false'] - r['cleared_false'])
        close(r['brier'] - prior['brier'], r['brier_change'])
    if 'alt' in r:
        assert len(r['parents']) == 13
        close(r['brier'], sum(r['parents'])/13)
        for key, total in [('alt', 208), ('swap', 90), ('did', 62)]:
            v = r[key]
            assert v['n'] == v['win'] + v['tie'] + v['loss']
            assert v.get('total', v['n']) == total


def check_traces(name, cfg, key, expected, steps, width):
    trace = decode(name+'.trace')
    assert len(trace) == expected and cfg['seeds'] == SEEDS
    assert set(trace) == {f'{mode}_{seed}_{fold}' for mode in cfg[key]
                          for seed in SEEDS for fold in range(4)}
    for tag, values in trace.items():
        assert tag+'.pt' in cfg['files'] and len(values) == steps
        for row in values:
            cells = [row] if width == 1 else row
            assert len(cells) == width and all(isfinite(x) and x >= 0 for x in cells)


def run():
    assert __debug__ and (HERE/'public.sha256').exists()
    for line in (HERE/'public.sha256').read_text().splitlines():
        tag, name = line.split(maxsplit=1)
        assert sha256(Path(name).read_bytes()).hexdigest() == tag, name
    assert json.loads(subprocess.check_output([sys.executable, '-I', '-B', str(HERE/'audit.py')])) == (
        json.loads((HERE/'recount.json').read_bytes()))
    with (ARCHIVE/'runs.csv').open() as fp:
        rows = list(csv.DictReader(fp))
    with (ARCHIVE/'commands.tsv').open() as fp:
        commands = list(csv.DictReader(fp, delimiter='\t'))
    manifests = decode('manifests')
    assert len(rows) == len(set(v['run'] for v in rows)) == len(manifests)
    assert [r['task'] for r in rows] == [c['task'] for c in commands]
    ok = {}
    for v, c in zip(rows, commands):
        name = v['task']
        lock = manifests[name]
        assert v['start'] <= v['end'] and re.fullmatch('[0-9a-f]{40}', v['commit'])
        assert all(re.fullmatch('[0-9a-f]{64}', tag) for tag in lock.values())
        for k, path in [('log', 'log'), ('launcher', 'launch.sh'), ('inputs', 'inputs.sha256'),
                        ('packages', 'packages')]:
            assert v[k] == lock[path]
        if v['exit'] != '0':
            continue
        if c['module'] == 'test':
            assert 'OK' in (ARCHIVE/(name+'.txt')).read_text()
        else:
            ok[c['module']] = name
            cfg = decode(name)
            if c['module'] in ('fit', 'surface_swap', 'events', 'complement', 'replay', 'tiles'):
                for f, pin in cfg['files'].items():
                    assert lock[f] == pin, (name, f)
    def data(k):
        return decode(ok[k])
    def ref(a, field, b):
        assert data(a)[field] == manifests[ok[b]]['done.json'], (a, field, b)
    for a, field, b in [('evaluate','trained','fit'), ('surface_swap','train','fit'),
                        ('events','trained','fit'), ('events','tiles','tiles'),
                        ('replay','trained','events'), ('complement','events','events'),
                        ('second','trained','complement'), ('bridge','trained','complement'),
                        ('selected','trained','complement'), ('selected','previous','second')]:
        ref(a, field, b)
    check_traces(ok['fit'], data('fit'), 'modes', 60, 10, 5)
    check_traces(ok['events'], data('events'), 'arms', 60, 60, 3)
    check_traces(ok['complement'], data('complement'), 'variants', 48, 60, 1)
    edits = data('surface_swap')
    assert edits['interventions'] == 2148 and edits['restore_rows'] == 5304
    assert len(data('evaluate')['methods']) == 10
    for m in data('evaluate')['methods'].values():
        assert set(m) == {*map(str, SEEDS), 'mean'}
        for row in m.values():
            warning(row['risk'])
            warning(row['measured'], row['risk'])
            for k in ('delta', 'double'):
                d = row[k]
                assert d['sign_n'] == d['correct']+d['wrong']+d['ties'] == d['n']-d['ambiguous']
                close(d['raw'], d['correct']/d['sign_n'])
                assert len(d['group_accuracy']) == 13
                close(d['scene_accuracy'], sum(d['group_accuracy'])/13)
    assert data('tiles')['verified'] == 312 and data('tiles')['cost_per_policy'] == 66924
    assert data('bridge')['cost'] == 66924
    warning(data('replay')['g4'])
    for model in data('replay')['models'].values():
        for k, r in model['stages'].items():
            warning(r, model['stages']['before_G4' if k.endswith('_G4') else 'before'])
    for name in ('geometry','point'):
        a, b = data('scope')['results'][name], data('replay')['pools'][name]
        assert a['physical'] == b['physical']
        budget = a['budget']
        for key in ('shared', 'trigger', 'retain'):
            assert budget[key] == b['budget'][key]
        for p in b['budget']['orders'].values():
            for method in p.values():
                assert method['4'] == budget['shared']['4']
        c = data('second')['pools'][name]
        assert c['scope']['four'] == budget['shared']['4']['sync'] == data('bridge')['methods'][name]['sync']
        assert c['two']['original']['sync'] == budget['shared']['2']['sync']
        for arm in c['two'].values():
            assert c['scope']['one'] <= sum(arm['by_parent']) == arm['sync'] <= c['two']['oracle']['sync']
            warning(arm['changes'], c['first'])
    cross = json.loads((HERE/'cross.json').read_text())
    for k, raw in data('second')['cross_four'].items():
        assert {t: n for t,n in cross[k].items() if t != 'groups'} == raw
        assert sum(raw[v] for v in ('neither', 'point', 'both', 'geometry')) == raw['n']
    for m in data('bridge')['methods'].values():
        assert m['sync'] <= data('bridge')['union'] and m['residual'] <= data('bridge')['union_residual']
        warning(m['post'], m['pre'])
    assert {r['task'] for r in rows if r['exit'] != '0'} == {'h68events1', 'h68bridge1'}
    assert (data('bridge')['plans']['plans.npz'] == manifests['h68bridge1']['plans.npz']
            == manifests[ok['bridge']]['plans.npz'])
    assert data('selected')['cost_per_arm'] == 1326*858
    assert data('selected')['requests'] == manifests[ok['selected']]['requests.csv']
    assert data('second')['selections'] == manifests[ok['second']]['selection.csv']
    for policy, pool in data('selected')['pools'].items():
        h3 = data('second')['pools'][policy]
        h4 = pool['selected']
        assert sum(row['n'] for row in pool['pairs']['by_overlap']) == 90
        assert h3['two']['reply']['sync'] == h4['shared']['sync']
        assert h3['two']['original']['sync'] == h4['original']['sync']
        for item in h4.values():
            cmp = item['reply_minus']
            assert sum(item['by_group']) == item['sync'] <= pool['first'] + pool['available']
            assert h4['reply']['sync'] - item['sync'] == cmp['gain'] - cmp['loss'] == sum(cmp['delta'])
            assert cmp['gain'] + cmp['loss'] <= item['meaningful'] <= item['switched']
            warning(item['score'], h3['first'])
            warning(item['combined'])
        for shift in pool['shifts'].values():
            warning(shift['score'], h3['initial'])
            warning(shift['vs_true'], pool['shifts']['0']['score'])
    print('Public locks and summaries verified.', len(rows), 'runs, 168 trained models.')


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('Do not disable assertions.')
    run()

"""Verify the released aggregate and render the complete ablation table."""
from pathlib import Path
import csv
import math
import hashlib
import json

ROOT = Path(__file__).resolve().parent


def near(a, b):
    assert math.isclose(a, b, rel_tol=0, abs_tol=1e-10), (a, b)


def read():
    with (ROOT/'runs.csv').open() as f:
        first, last = list(csv.DictReader(f))
    assert first['exit'] == '1' and last['exit'] == '0'
    assert first['manifest_sha256'] == 'f3bc1d1544d0ae6f7d2b78176fb994aae8f7919b1d2954103d087a38ddaf9871'
    data = (ROOT/'summary.json').read_bytes()
    assert hashlib.sha256(data).hexdigest() == last['evidence_sha256']
    return json.loads(data), json.loads((ROOT/'audit.json').read_bytes())


def check(r, audit):
    for k, m in r['risk'].items():
        for metric, n in [('brier', 759), ('location', 139), ('mirror', 55)]:
            d = m[metric]
            assert d['n'] == n
            near(d['micro'], d['total']/n)
            near(d['delta'], d['macro']-r['risk']['original'][metric]['macro'])
        t = r['transitions'][k]
        near(m['location']['total'], 87+t['gained']-t['lost'])
    for name, sets in r['split'].items():
        risk, loc = name.split('_')
        a = sets['all']
        assert a['both']+a['only_hit'] == r['risk'][loc]['location']['total']
        assert a['both']+a['only_alarm'] == r['risk'][risk]['alarms']['BLOCK']
        for k in a:
            assert a[k] == sets['supported'][k]+sets['missing'][k]
        for x in sets.values():
            assert x['both']+x['only_alarm']+x['only_hit']+x['neither'] == x['n']
    for method, rows in r['physical'].items():
        changes = audit['transitions'][method]
        for label, section in rows.items():
            m = section['methods']
            assert section['any_hit'] == m['first']['hit']+section['only_second']
            for entry in m.values():
                assert entry['hit'] == m['first']['hit']+entry['gain']-entry['loss']
                assert entry['hit'] <= section['any_hit']
            if label in ('BLOCK', 'silent_block'):
                q = [x for x in changes if not x['alarm'] or label == 'BLOCK']
                assert sum(x['hit'] for x in q) == m['fine']['gain']
                assert len(q)-sum(x['hit'] for x in q) == m['fine']['loss']
    groups = audit['match_groups']
    assert sum(g['n'] for g in groups) == r['matched']['represented']
    assert sum(g['addresses'] for g in groups) == r['matched']['matched']
    for name, data in r['matched']['methods'].items():
        near(sum(g['rates'][name] for g in groups)/len(groups), data['macro'][0])
    assert sum(c['addresses'][0] for c in r['mirror'].values()) == 24614


def report(r, audit):
    print('|H 读出|组均 Brier|报警 /139|自由误警 /617|接触误警 /3|排序 /55|组均排序|首选 /139|组均首选|得 / 失|')
    print('|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
    for name, v in r['risk'].items():
        alarms, mirror, loc = v['alarms'], v['mirror'], v['location']
        t = r['transitions'][name]
        print(f"|{name}|{v['brier']['macro']:.5f}|{alarms['BLOCK']}|{alarms['FREE']}|"
              f"{alarms['CONTACT']}|{mirror['total']:g}|{mirror['macro']:.2%}|"
              f"{loc['total']:g}|{loc['macro']:.2%}|{t['gained']} / {t['lost']}|")
    print()
    print('|读出|删一组 ΔBrier|删一组 Δ排序 pp|删一组 Δ定位 pp|Q1|Q2|Q3|')
    print('|---|---:|---:|---:|---:|---:|---:|')
    for name, v in r['risk'].items():
        parts = []
        for key, factor, digits in [('brier', 1, 5), ('mirror', 100, 2), ('location', 100, 2)]:
            lo, hi = v[key]['leave']
            parts.append(f'[{factor*lo:+.{digits}f}, {factor*hi:+.{digits}f}]')
        for case in r['cases']:
            a, b = case['changes'][name]
            parts.append(f'{a-b:+.4f}')
        print('|'+name+'|'+'|'.join(parts)+'|')
    print()
    v = [g['rates']['H']-g['rates']['G'] for g in audit['match_groups']]
    leave = [(sum(v)-x)/(len(v)-1) for x in v]
    print(f'匹配后 H 相对 G 的组均胜率差为 {100*sum(v)/len(v):+.2f} 个百分点，'
          f'逐一删组为 {100*min(leave):+.2f} 至 {100*max(leave):+.2f} 个百分点。')


if __name__ == '__main__':
    records, extra = read()
    check(records, extra)
    report(records, extra)

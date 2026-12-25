"""Check C8-D public arithmetic. Does not access any raw world or fit a head."""
import csv
import hashlib
import json
import math
from pathlib import Path

root = Path(__file__).resolve().parent


def equal(x, y):
    if not math.isclose(x, y, rel_tol=0., abs_tol=1e-10):
        raise ValueError((x, y))


def load():
    with (root/'runs.csv').open() as f:
        records = list(csv.DictReader(f))
    data = (root/'summary.json').read_bytes()
    if any(r['exit'] != '0' for r in records) or hashlib.sha256(data).hexdigest() != records[-1]['evidence_sha256']:
        raise ValueError('run record')
    return json.loads(data)


def verify(d):
    for source in d['depth'].values():
        for record in source['methods'].values():
            matrix = record['matrix']
            denom = list(map(sum, matrix))
            equal(sum(denom), source['valid'])
            equal(sum(row[i] for i, row in enumerate(matrix))/sum(denom), record['address'])
            values = []
            for j, n in enumerate(denom):
                if n:
                    v = matrix[j][j]/n
                    equal(v, record['by_bin'][j])
                    values.append(v)
                elif record['by_bin'][j] is not None:
                    raise ValueError('empty bin')
            equal(sum(values)/len(values), record['balanced'])
    for r in d['risk'].values():
        for key, n in [('location', 139), ('mirror', 55), ('brier', 759)]:
            s = r[key]
            equal(s['n'], n)
            equal(s['total']/n, s['micro'])
            equal(s['delta'], s['macro']-d['risk']['original'][key]['macro'])
    for case in d['cases']:
        x = case['change']
        for a in (0, 1):
            equal(x['original'][a], x['mean'][a]+x['residual'][a]+x['interaction'][a]-x['neither'][a])
        for p in case['peaks']:
            equal(sum(p['delta'])/8, p['mean'])
            for a in (0, 1):
                equal(sum(p['q'][a]), 1)
                equal(p['local'][a], sum(x*y for x, y in zip(p['delta'], p['q'][a], strict=True)))
                equal(p['residual'][a]+p['mean'], p['local'][a])
    for pair in d['matched']:
        equal(pair['values']['mean'], 0.)
        equal(pair['values']['residual'], pair['values']['original'])


def table(d):
    print('|H 读出|组均 Brier ↓|受阻报警 /139|自由误警 /617|接触误警 /3|镜像 /55|组均镜像|首选 /139|组均首选|')
    print('|---|---:|---:|---:|---:|---:|---:|---:|---:|')
    for name, r in d['risk'].items():
        a, m, l = r['alarms'], r['mirror'], r['location']
        print(f"|{name}|{r['brier']['macro']:.5f}|{a['BLOCK']}|{a['FREE']}|{a['CONTACT']}|"
              f"{m['total']:g}|{m['macro']:.2%}|{l['total']:g}|{l['macro']:.2%}|")


def sensitivity(d):
    print('|H 读出|有证首选 /105|删一组 ΔBrier|删一组 Δ镜像 (百分点)|删一组 Δ首选 (百分点)|')
    print('|---|---:|---:|---:|---:|')
    for name, r in d['risk'].items():
        pairs = []
        for key, scale, digits in [('brier', 1, 5), ('mirror', 100, 2), ('location', 100, 2)]:
            lo, hi = r[key]['leave']
            pairs.append(f'[{lo*scale:+.{digits}f}, {hi*scale:+.{digits}f}]')
        print(f"|{name}|{r['location']['total']:g} / 105|" + '|'.join(pairs) + '|')


def arithmetic(d):
    data = d['depth']['witness']
    mass = sum(data['methods']['original']['matrix'][1])/data['valid']
    print(f'穿透地址中第二档的归一质量占 {mass:.2%}。')
    print()
    print('|固定峰|共同增量|中档突出对 b−a 的贡献|近远差对 b−a 的贡献|同址局部 b−a|')
    print('|---|---:|---:|---:|---:|')
    for case in d['cases']:
        for label, peak in zip(('a', 'b'), case['peaks'], strict=True):
            x, y, z = peak['delta'][:3]
            m, center, slope = (x+y+z)/3, y-(x+z)/2, (z-x)/2
            a, b = peak['q']
            for q, v in zip((a, b), peak['local'], strict=True):
                equal(sum(q[3:]), 0)
                equal(m+(q[1]-1/3)*center+(q[2]-q[0])*slope, v)
            dc = (b[1]-a[1])*center
            ds = (b[2]-b[0]-a[2]+a[0])*slope
            equal(dc+ds, peak['local'][1]-peak['local'][0])
            print(f"|{case['case']} {label}|{m:.4f}|{dc:+.4f}|{ds:+.4f}|{dc+ds:+.4f}|")


if __name__ == '__main__':
    report = load()
    verify(report)
    table(report)
    print()
    sensitivity(report)
    print()
    arithmetic(report)

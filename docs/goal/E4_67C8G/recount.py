"""Print the preregistered tables from public, checksum-verified aggregates."""
import csv
from pathlib import Path
import hashlib
import json

root = Path(__file__).parent
runs = list(csv.DictReader((root/'runs.csv').open()))


def load(name):
    path = root/name
    row, = (r for r in runs if r['evidence'] == name)
    assert row['exit'] == '0' and hashlib.sha256(path.read_bytes()).hexdigest() == row['evidence_sha256']
    return json.loads(path.read_bytes())


def fmt(k):
    return '—' if k is None else f'{k*100:.2f}'


def risk(r):
    return ' / '.join(str(r[k]) for k in ('alarm', 'quiet', 'missing'))


methods = ('recent', 'near', 'diverse', 'geo', 'joint', 'shift', 'full')
for b, u in load('summary.json')['budgets'].items():
    print(f'### {b} 块')
    print()
    print('|方法|保住|可查|前二有证|首选|精查|组均保住 %|组均精查 %|票量 %|原漏警命中 /92|')
    print('|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
    for m in methods:
        d = u['methods'][m]
        v = d['block']
        assert 0 <= v['hit'] <= v['pool'] <= v['live'] <= v['kept'] <= v['supported'] == 105
        print(f"|{m}|{v['kept']}|{v['live']}|{v['pool']}|{v['first']}|{v['hit']}|"
              f"{fmt(v['macro_kept'])}|{fmt(v['macro_hit'])}|{fmt(v['mass'])}|{d['silent']['hit']}|")
    print()
    print('|联合相对对照|指标|新增 / 减少|组胜 / 组负|组均差 pp|逐一删组 pp|')
    print('|---|---|---:|---:|---:|---:|')
    for ref, comp in u['joint_vs'].items():
        for k in ('mass', 'kept', 'hit'):
            z = comp[k]
            print(f"|{ref}|{k}|{z['gain']} / {z['loss']}|{z['up']} / {z['down']}|"
                  f"{fmt(z['delta'])}|[{fmt(z['leave'][0])}, {fmt(z['leave'][1])}]|")
    print()
    print('|方法|受阻|自由|接触|固定分母受阻|固定分母自由|共同动作|组均 Brier|固定分母组均 Brier|共同镜像胜 / 对|')
    print('|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
    for m in methods:
        x = u['methods'][m]
        z, f = (x['risk']['all'][k] for k in ('logit', 'fixed'))
        c = x['risk']['common']
        r = x['mirror']['common']['logit']
        assert sum(z[t]['missing'] for t in ('BLOCK', 'FREE', 'CONTACT')) == 759-z['readable']
        print(f"|{m}|{risk(z['BLOCK'])}|{risk(z['FREE'])}|{risk(z['CONTACT'])}|"
              f"{risk(f['BLOCK'])}|{risk(f['FREE'])}|{c['logit']['n']}|"
              f"{c['logit']['macro_brier']:.5f}|{c['fixed']['macro_brier']:.5f}|"
              f"{r['wins']:g} / {r['readable']}|")
    print()

g = load('g5summary.json')
print('### G5 物理复核及额外成本')
print()
print('|策略|精查块|当前像素逻辑读取|确认|无机会|受阻拒绝|受阻未决|自由未决|接触未决|')
print('|---|---:|---:|---:|---:|---:|---:|---:|---:|')
for m in ('V3', *methods, 'current_all'):
    t = g['results'][m]
    for label, n in [('BLOCK', 139), ('FREE', 617), ('CONTACT', 3)]:
        assert sum(t.get(label+'_'+j, 0) for j in ('PASS', 'REJECT', 'UNKNOWN')) == n
        assert t.get(label+'_PASS', 0) == 0
    pixels = t.get('pixel_reads', 0) if m != 'current_all' else 23*g['current_all_pixels_per_history']
    print(f"|{m}|{t.get('tiles', 0)}|{pixels}|{t.get('confirmed', '—')}|{t.get('no_opportunity', '—')}|"
          f"{t['BLOCK_REJECT']}|{t['BLOCK_UNKNOWN']}|{t['FREE_UNKNOWN']}|{t['CONTACT_UNKNOWN']}|")

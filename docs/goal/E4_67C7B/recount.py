"""Verify public group totals and render the alarm and localization comparison."""
from pathlib import Path
import json
from math import isclose
from statistics import mean

root = Path(__file__).resolve().parent
groups = json.loads((root/'groups.json').read_bytes())
record = json.loads((root/'summary.json').read_bytes())
stats = record['stats']


def eq(a, b):
    if not isclose(a, b, rel_tol=1e-11, abs_tol=1e-11):
        raise ValueError((a, b))


def macro(series, row):
    eq(mean(series), row['macro'])
    if len(series) > 1:
        leave = [mean(series[:i]+series[i+1:]) for i in range(len(series))]
        eq(min(leave), row['leave'][0])
        eq(max(leave), row['leave'][1])


for metric, rows in groups['metrics'].items():
    for j, method in enumerate(('axis', 'full', 'avg'), 1):
        item = stats[metric][method]
        eq(sum(r[0] for r in rows), item['n'])
        eq(sum(r[j] for r in rows), item['total'])
        macro([r[j]/r[0] for r in rows], item)
        macro([(r[2]-r[j])/r[0] for r in rows], item['diff'])
common = groups['common']
macro([mean(d for d, w in g) for g in common], stats['direction']['full'])
macro([mean(w-.5 for d, w in g) for g in common], record['detail']['common_win_minus_half'])
rows = groups['new_block']
n = sum(r[-1] for r in rows)
eq(n, stats['BLOCK']['full']['total']-stats['BLOCK']['axis']['total'])
none = sum(r[-1] for r in rows if not r[0])
new = sum(r[-1] for r in rows if r[1:3] == [0, 1] and r[4] == 1)
old = sum(r[-1] for r in rows if r[1:3] == [1, 1] and r[4] == 0)
eq(n, none+new+old)
eq(old, record['detail']['witness']['+-']['only_and_needed'])
eq(n-none, record['detail']['witness']['+-']['only_alarm'])

ink, sub = '#152a42', '#435771'
teal, amber, gray = '#00766a', '#b25316', '#657389'
print('<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="472" viewBox="0 0 1000 472">')
print('<title>LECS C7-B. Seven new BLOCK alarms, split by the need for local evidence.</title>')
print('<rect width="1000" height="472" fill="#f8fafc"/>')


def label(x, y, text, size=16, color=ink, weight=400):
    print(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" '
          f'fill="{color}" font-family="Arial, sans-serif">{text}</text>')


label(30, 36, 'LECS    /    C7-B     •     Frozen joint readout     /     V11 development set', 16, sub, 600)
label(30, 79, f'What changed in the {n} new BLOCK alarms?', 29, ink, 700)
for i, (value, title, note, color) in enumerate([
        (none, 'No witness', 'No supporting block in scope', gray),
        (new, 'New first hit', 'Alarm survives withdrawal', amber),
        (old, 'Already a hit', 'Alarm lost on withdrawal', teal)]):
    x = 30+i*318
    print(f'<rect x="{x}" y="103" width="302" height="106" fill="white"/>')
    print(f'<rect x="{x}" y="103" width="302" height="5" fill="{color}"/>')
    label(x+14, 155, value, 36, color, 700)
    label(x+55, 153, title, 21, ink, 600)
    label(x+14, 188, note, 16, sub)
label(30, 250, 'Aligned local detail improves retrieval over misplaced detail', 22, ink, 700)
for j, (key, name, color) in enumerate([('avg', 'Shifted residual, mean', gray),
                                        ('axis', 'Axis alone', sub), ('full', 'Aligned residual', teal)]):
    v = stats['top'][key]['total']
    y = 277+42*j
    label(30, y+16, name, 17)
    print(f'<rect x="254" y="{y}" width="560" height="19" fill="#dfe6ec"/>')
    print(f'<rect x="254" y="{y}" width="{560*v/139:.2f}" height="19" fill="{color}"/>')
    label(830, y+16, f'{v:g} / 139', 17, ink, 600)
label(30, 424, 'Withdrawal removes the residual at all supporting addresses. Axis and geometry stay fixed.', 16, sub)
label(30, 450, 'All three settings use the same candidates. The 25 shifts do not add observations.', 16, sub)
print('</svg>')

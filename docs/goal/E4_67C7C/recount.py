"""Audit all public V11 grouped contrasts, emit a vector figure without dependencies."""
from pathlib import Path
from math import isclose
from statistics import mean
import json

root = Path(__file__).resolve().parent
data = json.loads((root/'groups.json').read_bytes())
stats = json.loads((root/'summary.json').read_bytes())['stats']


def eq(a, b):
    if not isclose(a, b, abs_tol=1e-11, rel_tol=1e-11):
        raise ValueError((a, b))


def verify(values, s):
    eq(mean(values), s['macro'])
    eq(len(values), s['groups'])
    if len(values) > 1:
        leave = [mean(values[:i]+values[i+1:]) for i in range(len(values))]
        eq(min(leave), s['leave'][0])
        eq(max(leave), s['leave'][1])


if set(data['rows']) != set(stats):
    raise ValueError('scope')
for k, rows in data['rows'].items():
    for j, m in enumerate(data['columns'][1:len(rows[0])], 1):
        s = stats[k][m]
        eq(sum(v[0] for v in rows), s['n'])
        eq(sum(v[j] for v in rows), s['total'])
        verify([r[j]/r[0] for r in rows], s)
        verify([(r[1]-r[j])/r[0] for r in rows], s['diff'])

ink, muted, teal, rust = '#162e4c', '#475d76', '#006e65', '#b04e21'


def label(x, y, value, size=16, color=ink, weight=400, anchor='start'):
    print(f'<text x="{x}" y="{y}" font-family="Arial,sans-serif" font-weight="{weight}" '
          f'font-size="{size}" fill="{color}" text-anchor="{anchor}">{value}</text>')


print('<svg xmlns="http://www.w3.org/2000/svg" width="1120" height="540" viewBox="0 0 1120 540">')
print('<title>Shared features and independent outputs on the V11 development histories</title>')
print('<rect width="1120" height="540" fill="#f7f9fc"/>')
label(32, 37, 'LECS    /    C7-C     •     HY B33     /     V11 development histories', 16, muted, 600)
label(32, 82, 'When one reader misses, can the other still help?', 29, ink, 700)
names = dict(shared='Shared encoder', independent='Separate encoders', tied='One score',
             geometry='Geometry only', shift='Shifted residual', no_j='Remove J at test',
             linear='Refit without J', c4='C4 reference')
for j, (metric, title, denominator, color) in enumerate([
        ('fixed_miss', 'First hits', '92 C4 misses', teal),
        ('missing_alarm', 'Alarms', '34 blocks without support', ink),
        ('FREE', 'False alarms', '617 free candidates', rust)]):
    x = 235+j*295
    limit = stats[metric]['shared']['n']
    label(x, 125, title, 20, color, 600)
    label(x, 148, denominator, 15, muted)
    for i, (key, name) in enumerate(names.items()):
        value = stats[metric][key]['total']
        y = 167+39*i
        if j == 0:
            label(32, y+16, name, 16, ink, 700 if i == 0 else 400)
        w = 205*value/limit
        print(f'<rect x="{x}" y="{y}" width="205" height="17" fill="#dfe6ee"/>')
        print(f'<rect x="{x}" y="{y}" width="{w:.3f}" height="17" fill="{color}"/>')
        label(x+220, y+15, f'{value:g}', 16, ink, 600)
label(32, 507, 'Each bar uses the full denominator shown. A first hit locates a block with a historical penetration point.', 16, muted)
label(32, 529, 'All readers use the same candidate histories. No action was executed.', 16, muted)
print('</svg>')

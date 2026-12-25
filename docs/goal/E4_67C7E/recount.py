"""Recount grouped outcomes without publishing histories, then render an SVG."""
from math import isclose
from pathlib import Path
from statistics import mean
import json

root = Path(__file__).resolve().parent
data = json.loads((root/'groups.json').read_bytes())
stats = json.loads((root/'summary.json').read_bytes())['stats']


def eq(x, y):
    if not isclose(x, y, rel_tol=1e-11, abs_tol=1e-11):
        raise ValueError((x, y))


def check_means(series, row):
    eq(mean(series), row['macro'])
    eq(len(series), row['groups'])
    if len(series) > 1:
        leave = [mean(series[:j]+series[j+1:]) for j in range(len(series))]
        eq(min(leave), row['leave'][0])
        eq(max(leave), row['leave'][1])


if set(stats) != set(data['rows']):
    raise ValueError('missing measure')
for k, rows in data['rows'].items():
    for j, m in enumerate(data['methods'][k]):
        item = stats[k][m]
        eq(sum(r[0] for r in rows), item['n'])
        eq(sum(r[1][j] for r in rows), item['total'])
        check_means([r[1][j]/r[0] for r in rows], item)
        check_means([(r[1][0]-r[1][j])/r[0] for r in rows], item['diff'])

time = json.loads((root/'temporal.json').read_bytes())['metrics']
counts = json.loads((root/'overlap.json').read_bytes())
for kind in ('move', 'remove'):
    sub = time[kind+'_0.8']['strata']['old']
    eq(sub['absolute_drops']['full']['wins'], counts['temporal_at_08'][kind]['full_drops'])
    for name, x in sub['versus_color'].items():
        eq(x['n'], x['wins']+x['ties']+x['losses'])
        eq(x['macro'], mean(x['by_family']))
net = counts['v11']
eq(net['gain']-net['loss'], stats['top']['c4']['diff']['total'])
ink, muted, blue, rust = '#112f49', '#456079', '#00766f', '#a64519'


def label(x, y, t, size=17, color=ink, weight=400):
    print(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" '
          f'font-family="DejaVu Sans, sans-serif" fill="{color}">{t}</text>')


def bar(x, y, w, h, fill):
    print(f'<rect x="{x}" y="{y}" width="{w:.2f}" height="{h}" fill="{fill}" rx="2"/>')


print('<svg xmlns="http://www.w3.org/2000/svg" width="1140" height="536" viewBox="0 0 1140 536">')
print('<title>C7-E physical query forecasts, open search and evidence change</title>')
bar(0, 0, 1140, 536, '#f9fbfc')
label(34, 41, 'C7-E    /    Predicting a query result and choosing where to look', 25, ink, 700)
label(34, 80, 'A    Fixed C4 address', 20, ink, 700)
label(34, 105, 'Support Brier score · 759 candidates · lower is better', 15, muted)
label(592, 80, 'B    One open query per action', 20, ink, 700)
label(592, 105, 'Confirmed first hits · 139 blocked actions · higher is better', 15, muted)
for k, (m, name) in enumerate([('full', 'HY four states'), ('binary', 'HY binary'),
                               ('geometry', 'Geometry'), ('vae', 'VAE'), ('c4', 'C4'), ('cg', 'CG')]):
    color = blue if k == 0 else muted
    y = 136+29*k
    if m in stats['fixed']:
        val = stats['fixed'][m]['macro']
        label(34, y, name, 16, color)
        bar(180, y-12, 260*val/.12, 12, color)
        label(450, y, f'{val:.5f}', 16, color)
    val = stats['top'][m]['total']
    label(592, y, name, 16, color)
    bar(737, y-12, 305*val/105, 12, color)
    label(1055, y, int(val), 16, color)
label(34, 267, 'The four-state model gained 6 hits over C4', 16, rust, 600)
label(34, 290, 'and lost 11, including 3 original commands.', 16, rust, 600)
bar(34, 313, 1065, 1, '#bfcbd4')
label(34, 347, 'C    Moving closer can lower support even when the old address still contains evidence', 19, ink, 700)
label(34, 375, '0.8 m · support fell more than in a matched color change · separate C5 scenes', 16, muted)
for k, (event, group, name) in enumerate([('remove', 'old', 'Removed'),
                                          ('move', 'kept', 'Closer · still present at old address'),
                                          ('move', 'lost_inside', 'Closer · evidence elsewhere')]):
    z = time[event+'_0.8']['strata'][group]['versus_color']['full']
    y = 414+38*k
    label(34, y, name, 16)
    for j in range(z['n']):
        bar(380+j*13, y-14, 10, 16, (blue if k == 0 else rust) if j < z['wins'] else '#d3dfe6')
    label(1025, y, f"{z['wins']} / {z['n']}", 17, ink, 700)
print('</svg>')

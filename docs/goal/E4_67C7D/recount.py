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
        if 'history_first' in item:
            eq(sum(r[2] for r in rows), item['history_first']['n'])
            check_means([r[3][j]/r[2] for r in rows], item['history_first'])
            check_means([(r[3][0]-r[3][j])/r[2] for r in rows], item['history_diff'])

ink, slate, warm, teal = '#183151', '#496177', '#b55420', '#006e65'


def label(x, y, text, size=16, color=ink, weight=400):
    print(f'<text font-family="Arial,sans-serif" font-size="{size}" font-weight="{weight}" '
          f'fill="{color}" x="{x}" y="{y}">{text}</text>')


print('<svg xmlns="http://www.w3.org/2000/svg" width="1120" height="485" viewBox="0 0 1120 485">')
print('<title>Paired evidence prediction and the cost of changing the readout</title>')
print('<rect width="1120" height="485" fill="#f8fafc"/>')
label(30, 38, 'LECS    /    C7-D     •     Frozen HY B33     /     V11 development histories', 16, slate, 600)
label(30, 84, 'What changes for the candidates C4 missed?', 28, ink, 700)
methods = dict(relation='Paired evidence', unpaired='No pair loss', geometry='Geometry only',
               shift='H shifted', slot='H slot mean', independent='Separate encoders', c4='C4 reference')
for i, (key, title, note, color) in enumerate([
        ('old_rescue', 'New leads', '45 C4 double misses', teal),
        ('old_loss', 'Lost leads', '94 with a C4 lead', warm),
        ('FREE', 'False alarms', '617 free actions', warm)]):
    x = 232+292*i
    label(x, 130, title, 20, color, 700)
    label(x, 154, note, 15, slate)
    for j, (m, name) in enumerate(methods.items()):
        v = stats[key][m]
        n, count = v['n'], int(v['total'])
        y = 171+35*j
        if not i:
            label(30, y+15, name, 16, ink, 700 if j == 0 else 400)
        print(f'<rect x="{x}" y="{y}" width="213" height="17" fill="#dfe6ee"/>')
        print(f'<rect x="{x}" y="{y}" width="{213*count/n:.4f}" height="17" fill="{color}"/>')
        label(x+226, y+15, count, 16, ink, 600)
label(30, 444, 'On blocked actions, a lead is an alarm or a first hit on a supporting block. Hits require offline ground truth.', 16, slate)
label(30, 468, 'Bars show the fraction of the denominator above each column. No action was executed.', 16, slate)
print('</svg>')

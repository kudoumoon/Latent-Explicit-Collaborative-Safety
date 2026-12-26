"""Render the C5 summary from the published aggregate and paired counts."""
from html import escape
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MAIN = json.loads((ROOT/'response_summary.json').read_text())['C5']['all']['methods']
PAIRS = json.loads((ROOT/'cross.json').read_text())['pairs']['equal_rgb_depth_features']
CASES = [q for q in json.loads((ROOT/'context.json').read_text())['records'] if q['equal']]
INK, TEAL, BLUE, GOLD = '#132e46', '#047267', '#315da4', '#ac4e18'
data = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1120 616" width="1120" height="616">',
        '<title>General performance and the matching of two visually similar events</title>',
        '<rect width="1120" height="616" rx="12" fill="#f8fafc"/>']


def label(x, y, text, size=16, bold=False, color=INK, anchor='start'):
    data.append(f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" '
                f'font-family="DejaVu Sans, sans-serif" font-weight="{700 if bold else 400}" '
                f'text-anchor="{anchor}">{escape(str(text))}</text>')


def bar(x, y, w, h, color):
    data.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="3" fill="{color}"/>')


label(34, 39, 'LECS    /    E4.67-C8-H       +       C5    ·    DEVELOPMENT', 14, True, TEAL)
label(34, 81, 'A higher average can hide failures on displaced obstacles', 29, True)
label(34, 114, 'Left: six held-out layout families.   Right: ten paired removals and approaches with matching local inputs.', 17)
for x, title, sub in [(34, 'Representation', 'Frozen HY + linear probes'),
                      (326, 'Macro recall', '336 sides   ·   3 classes'),
                      (754, 'Changed side', 'Both events'),
                      (939, 'Both sides', 'All four labels')]:
    label(x, 163, title, 18, True)
    label(x, 186, sub, 14)
bar(34, 199, 1050, 2, '#d1dee8')
arms = [('H_norm', 'B33 difference norm'), ('H_global', 'Global difference'),
        ('H8', 'Single slot H8'), ('H_delta', 'B33 difference'),
        ('H_unit', 'Unit direction'), ('RGB_stat', 'RGB statistics'),
        ('cheap', 'RGB stats + low-res depth'), ('cheap_H', 'Local inputs + B33 diff.')]
for j, (key, name) in enumerate(arms):
    v = MAIN[key]['macro']
    a = PAIRS['methods'][key]['both']
    b = sum(q['both_sides'][key] for q in CASES)
    y = 230+41*j
    color = TEAL if key in ('H_delta', 'H_unit') else GOLD if key == 'cheap_H' else BLUE
    label(34, y, name, 17, color != BLUE, color)
    bar(326, y-14, 282, 15, '#e3eaf1')
    bar(326, y-14, round(282*v, 3), 15, color)
    label(694, y, f'{100*v:.2f}%', 16, True, color, 'end')
    for x, count in [(754, a), (939, b)]:
        for i in range(10):
            bar(x+10*i, y-14, 8, 15, color if i < count else '#dce5ed')
        label(x+129, y, count, 17, True, color, 'end')
bar(34, 539, 1050, 2, '#d1dee8')
label(34, 568, 'Post hoc subset   /   Old patch identical at frames 4 and 8. Frame 7 and nearby pixels still differ.', 16, True)
label(34, 595, 'One square = one layout pair. Event labels describe obstacle changes, not safe actions or executed movements.', 15)
print('\n'.join(data+['</svg>']))

"""Generate the report chart from the two released aggregates with Python 3."""
from pathlib import Path
import json

base = Path(__file__).resolve().parent
s = json.loads((base/'summary.json').read_text())['decomposition']['joint']['matched']
g = json.loads((base/'support.json').read_text())['mirror_groups']
teal, gold, navy, grey = '#01756F', '#AC5212', '#17324B', '#50647C'
out = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1000 390">',
       '<rect width="1000" height="390" rx="15" fill="#F5F8FA"/>']


def label(x, y, t, size=15, c=navy, align='start'):
    out.append(f'<text x="{x}" y="{y}" fill="{c}" font-family="sans-serif" '
               f'font-size="{size}" text-anchor="{align}">{t}</text>')


def bar(x, y, w, h, c):
    out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{c}"/>')


label(30, 42, 'A    Alarms lost after replacing H', 21)
n = int(s['alarm']['total'])
label(30, 72, f'{n} initial alarms among 96 matched blocked actions', 15, grey)
for j, (k, t) in enumerate([('top', 'Top block'), ('control', 'Matched controls'),
                             ('all_support', 'All witness blocks')]):
    v = int(s[k+'_lost']['total'])
    y = 107+j*79
    label(30, y, t)
    label(440, y, f'{v} / {n}', 16, navy, 'end')
    bar(30, y+10, 410, 22, '#DEE6ED')
    bar(30, y+10, 410*v/n, 22, teal)
label(30, 350, 'Control replacement also added one alarm.', 15, grey)
bar(481, 25, 1, 334, '#CBD8E0')
label(515, 42, 'B    Correct mirror rankings by group', 21)
label(515, 72, 'C4 joint', 16, teal)
label(614, 72, 'NoPeWorld Prediction', 16, gold)
for j, v in enumerate(g):
    x = j*46 + 555
    if v['n'] == 12:
        bar(x-20, 92, 42, 225, '#F8E8D7')
    for k, offset, color in [('joint', -14, teal), ('NPW', 1, gold)]:
        height = v[k]*11
        bar(x+offset, 277-height, 13, height, color)
        label(x+offset+6.5, 269-height, int(v[k]), 12, color, 'middle')
    label(x, 306, v['n'], 14, navy, 'middle')
bar(530, 277, 430, 1, grey)
label(515, 350, 'Pairs per group, sorted by group size', 15, grey)
out.append('</svg>')
print('\n'.join(out))

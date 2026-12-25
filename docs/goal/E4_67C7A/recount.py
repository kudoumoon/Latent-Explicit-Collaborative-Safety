"""Verify 7 core endpoint tables from group-only data and emit the report chart."""
import json
from pathlib import Path
from statistics import mean

d = Path(__file__).resolve().parent
groups = json.loads((d/'groups.json').read_text())
score = json.loads((d/'summary.json').read_text())['stats']


def verify(a, b):
    if abs(a-b) > 1e-10:
        raise ValueError((a, b))


for k, rows in groups['groups'].items():
    table = score[k]
    n = sum(row['n'] for row in rows)
    verify(n, table['n'])
    verify(len(rows), table['groups'])
    cols = {m: [row['sums'][j]/row['n'] for row in rows] for j, m in enumerate(groups['names'])}
    for arm in ('joint', 'risk'):
        for tag, lo, hi in [('avg', 1, 13), ('near', 1, 3), ('far', 4, 13)]:
            vals = [cols[f'{arm}/roll{i:02}'] for i in range(1, 26) if lo <= min(i, 26-i) <= hi]
            cols[arm+'/'+tag] = [mean(v) for v in zip(*vals)]
    for m, v in cols.items():
        r = table['methods'][m]
        total = sum(row['n']*j for row, j in zip(rows, v))
        verify(total, r['total'])
        verify(total/n, r['micro'])
        verify(mean(v), r['macro'])
        for arm in ('joint', 'risk'):
            if arm in r:
                a = [f-u for f, u in zip(cols[arm+'/full'], v)]
                verify(mean(a), r[arm]['delta'])
                leave = [mean(a[:j]+a[j+1:]) for j in range(len(a))]
                verify(min(leave), r[arm]['leave'][0])
                verify(max(leave), r[arm]['leave'][1])

teal, gold, navy, grey = '#01756F', '#A24816', '#17324B', '#50647C'
svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1050 430">',
       '<rect width="1050" height="430" rx="15" fill="#F5F8FA"/>']


def label(x, y, t, size=15, color=navy, anchor='start'):
    svg.append(f'<text x="{x}" y="{y}" fill="{color}" font-family="sans-serif" '
               f'font-size="{size}" text-anchor="{anchor}">{t}</text>')


def line(x, y, x2, y2, color='#D6E1E7', width=1):
    svg.append(f'<path d="M{x} {y} L{x2} {y2}" stroke="{color}" stroke-width="{width}"/>')


def dot(x, y, color, radius):
    svg.append(f'<circle cx="{x}" cy="{y}" r="{radius}" fill="{color}"/>')


def value(m, k):
    return score[k]['methods']['joint/'+m]['macro']


label(32, 41, 'A    First-choice witness vs. horizontal shift', 20)
label(32, 71, 'Group mean over 9 groups with blocked actions', 15, grey)
for v in range(0, 61, 15):
    y = 347-v*4
    line(76, y, 496, y)
    label(64, y+5, f'{v}%', 13, grey, 'end')
for i in range(-12, 14):
    x = 82+(i+12)*16
    m = f'roll{i%26:02}' if i else 'full'
    y = 347-400*value(m, 'top')
    line(x, 347, x, y, teal if not i else '#9EB9C7', 3)
    dot(x, y, teal if not i else grey, 6 if not i else 4)
    if i in (-12, -6, 0, 6, 13):
        label(x, 368, i, 13, grey, 'middle')
label(282, 120, f"Aligned {100*value('full', 'top'):.1f}%", 15, teal)
label(282, 405, 'Circular shift in 32 px columns', 15, grey, 'middle')
line(521, 28, 521, 399)
label(553, 41, 'B    Alarms at the same threshold', 20)
dot(559, 67, teal, 5)
label(572, 72, 'Blocked / 139', 15, teal)
dot(738, 67, gold, 5)
label(751, 72, 'Free / 617', 15, gold)
for j, (m, name) in enumerate([('full', 'Aligned'), ('axis', 'Row + col'),
                              ('slot', 'Slot'), ('template', 'Template')]):
    y = 134+j*65
    label(553, y+5, name)
    for delta, k, color in [(-11, 'BLOCK', teal), (11, 'FREE', gold)]:
        v = int(score[k]['methods']['joint/'+m]['total'])
        line(663, y+delta, 663+v*6, y+delta, color, 12)
        label(673+v*6, y+delta+5, v, 14, color)
label(553, 405, 'Counts only. No candidate was executed.', 15, grey)
print('\\n'.join(svg+['</svg>']))

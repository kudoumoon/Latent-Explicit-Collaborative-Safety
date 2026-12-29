"""Public figure for C8-B. Each marked row is one quartet, not an independent sample."""
import json
from math import exp
from pathlib import Path

cases = json.loads(Path(__file__).with_name('summary.json').read_bytes())['cases']
ink, muted, teal, rust, grid = '#132c48', '#465e76', '#007669', '#b54819', '#d7e1ea'


def text(x, y, s, size=16, color=ink, bold=False, align='start'):
    print(f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" '
          f'font-weight="{700 if bold else 400}" text-anchor="{align}">{s}</text>')


def line(x, y, x2, y2, color=grid, width=1, dash='none'):
    print(f'<line x1="{x}" y1="{y}" x2="{x2}" y2="{y2}" stroke="{color}" '
          f'stroke-width="{width}" stroke-dasharray="{dash}"/>')


def rect(x, y, w, h, color):
    print(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{color}" rx="2"/>')


print('<svg xmlns="http://www.w3.org/2000/svg" width="1100" height="590" '
      'viewBox="0 0 1100 590" font-family="DejaVu Sans, sans-serif">')
print('<title>Paired exchanges of hidden states at verified source addresses</title>')
rect(0, 0, 1100, 590, 'white')
text(34, 34, 'E4.67-C8-B     /     Frozen C4     /     Two matched history pairs', 15, muted, True)
text(34, 77, 'Which historical addresses change the alarm score?', 28, ink, True)
text(34, 110, 'Replace the same addresses on both routes with hidden states from the paired, free history.', 17)
text(34, 159, 'A    Drop in risk logit on blocked route a', 18, ink, True)
text(658, 159, 'B    Risk score after source exchange', 18, ink, True)
rect(35, 181, 13, 13, teal)
text(56, 193, 'Verified source', 15)
rect(209, 181, 13, 13, rust)
text(230, 193, 'Matched control', 15)
text(659, 192, 'Before → after  /  alarm at 50%', 15, muted)
for tick in range(5):
    x = 140+90*tick
    text(x, 234, f'{tick/4:g}', 14, muted, align='middle')
    line(x, 244, x, 490)
text(751, 234, 'a · blocked', 16, muted, True, 'middle')
text(962, 234, 'b · free', 16, muted, True, 'middle')
line(626, 140, 626, 490)
for i, c in enumerate(cases):
    y = 284+82*i
    line(34, y-40, 1066, y-40)
    text(34, y-2, c['case'], 19, ink, True)
    text(34, y+21, str(c['match']['eligible'])+' blocks', 14, muted)
    for j, (key, color) in enumerate([('support', teal), ('control', rust)]):
        drop = c['swaps'][key]['remove'][0]
        h = y - 14 + j*28
        rect(140, h-8, drop*360, 16, color)
        text(151+drop*360, h+5, f'{drop:.3f}', 15, color, True)
    for k in [0, 1]:
        old = 100/(1+exp(-c['base'][1][k]))
        new = 100*c['swaps']['support']['probabilities'][1][k]
        text(751+211*k, y+6, f'{old:.2f} → {new:.2f}%', 17, ink, True, 'middle')
line(34, 490, 1066, 490)
text(34, 526, 'No alarm changed after withdrawing the verified sources. Q1 kept its false alarm on route b.', 17, ink, True)
text(34, 558, 'Q2 and Q3 share one history pair. Block counts differ. Compare sources and controls within each row.', 15, muted)
print('</svg>')

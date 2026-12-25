"""Render the b receiver's full score under all four shared-domain combinations."""
import json
from pathlib import Path

cases = json.loads(Path(__file__).with_name('summary.json').read_bytes())['cases']
ink, sub, grid = '#142d49', '#496278', '#d5e0e5'


def text(x, y, s, size=16, color=ink, bold=False, align='start'):
    print(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" '
          f'font-weight="{700 if bold else 400}" text-anchor="{align}">{s}</text>')


def box(x, y, width, height, fill):
    print(f'<rect x="{x}" y="{y}" width="{width}" height="{height}" rx="4" fill="{fill}"/>')


print('<svg xmlns="http://www.w3.org/2000/svg" width="1100" height="570" '
      'viewBox="0 0 1100 570" font-family="DejaVu Sans, sans-serif">')
print('<title>LECS C8-C. Risk on the free route, conditional on two readout weights.</title>')
box(0, 0, 1100, 570, 'white')
text(30, 35, 'E4.67-C8-C     /     Frozen C4     /     V11 development histories', 15, sub, True)
text(30, 78, 'Can either weighting step explain the false alarm on route b?', 27, ink, True)
text(30, 111, 'Change weights only at shared addresses. Keep the baseline and exclusive addresses of route b.', 17)
text(30, 150, 'a = blocked route      b = free route', 16, sub)
for x, color, label in [(595, '#cdebe5', 'Below 50%'), (756, '#fce1d2', 'Alarm at 50% or above')]:
    box(x, 135, 21, 19, color)
    text(x+29, 150, label, 15, sub)
for i, c in enumerate(cases):
    x = 30+354*i
    text(x, 203, f"{c['case']}    /    history pair {c['group']}", 18, ink, True)
    text(x, 245, 'Address', 15, sub, True)
    text(x+143, 245, 'Depth b', 15, sub, True, 'middle')
    text(x+262, 245, 'Depth a', 15, sub, True, 'middle')
    for p in (1, 0):
        y = 260+(1-p)*89
        text(x+30, y+46, 'b' if p else 'a', 18, ink, True)
        for r in (1, 0):
            u = x+86+(1-r)*119
            value = c['full']['prob'][1][p][r]
            name = { (1, 1): 'Original', (1, 0): 'Depth only',
                     (0, 1): 'Address only', (0, 0): 'Both'}[p, r]
            box(u, y, 114, 84, '#fce1d2' if value >= .5 else '#cdebe5')
            text(u+57, y+36, f'{value:.2%}', 20, ink, True, 'middle')
            text(u+57, y+62, name, 14, sub, False, 'middle')
print(f'<path d="M30 464H1068" stroke="{grid}"/>')
text(30, 498, 'Q1 falls below threshold with either swap alone. Combining the two brings the score back to 50.93%.', 17, ink, True)
text(30, 535, 'Q2 and Q3 share a history pair. Swapped scores are offline calculations, not observed action outcomes.', 16, sub)
print('</svg>')

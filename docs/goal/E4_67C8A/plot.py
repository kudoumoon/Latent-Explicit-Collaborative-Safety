"""Render the three frozen C4 comparisons, using only the public report data."""
import json
from pathlib import Path

cases = json.loads(Path(__file__).with_name('summary.json').read_bytes())['cases']
ink, muted, teal, orange, grid = '#172f48', '#496177', '#08756b', '#b14b1e', '#d6e0e8'


def text(x, y, value, size=16, color=ink, weight=400, align='start'):
    print(f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" '
          f'font-weight="{weight}" text-anchor="{align}">{value}</text>')


def line(x, y, u, v, color=grid, width=1, dash='none'):
    print(f'<line x1="{x}" y1="{y}" x2="{u}" y2="{v}" '
          f'stroke="{color}" stroke-width="{width}" stroke-dasharray="{dash}"/>')


def dot(x, y, color, solid):
    fill = color if solid else 'white'
    print(f'<circle cx="{x}" cy="{y}" r="6" fill="{fill}" stroke="{color}" stroke-width="2.4"/>')


print('<svg xmlns="http://www.w3.org/2000/svg" width="1100" height="534" '
      'viewBox="0 0 1100 534" font-family="DejaVu Sans, sans-serif">')
print('<title>E4.67-C8-A · C4 paired history response</title>')
print('<rect width="1100" height="534" fill="white"/>')
text(32, 35, 'E4.67-C8-A     /     C4 joint head     /     V11 development histories', 15, muted, 600)
text(32, 77, 'Does the risk score change more for the blocked route?', 27, ink, 700)
dot(39, 109, ink, False)
text(54, 115, 'Both routes free', 16)
dot(225, 109, ink, True)
text(240, 115, 'Only route a blocked', 16)
line(454, 109, 490, 109, muted, 2, '5 4')
text(502, 115, 'Alarm threshold 0.5', 16)
text(32, 163, 'Pair', 15, muted, 600)
text(110, 163, 'Case', 15, muted, 600)
text(189, 163, 'Route', 15, muted, 600)
text(741, 163, 'Risk score (%)', 15, muted, 600)
text(908, 163, 'Δ logit', 15, muted, 600)
text(1040, 163, 'Δa − Δb', 15, muted, 600, 'middle')
for p in range(0, 101, 25):
    x = 290 + p * 4.1
    text(x, 163, str(p) + '%', 14, muted, align='middle')
    line(x, 176, x, 458, muted if p == 50 else grid, 1.6 if p == 50 else 1,
         '5 4' if p == 50 else 'none')
for i, c in enumerate(cases):
    y = 222 + 94*i
    r = c['methods']['joint']
    if i == 0 or cases[i-1]['group'] != c['group']:
        line(30, y-47, 1070, y-47)
        text(46, y+6, str(c['group']), 18, ink, 700)
    else:
        line(100, y-47, 1070, y-47)
    text(110, y+6, c['case'], 18, ink, 600)
    text(1040, y+6, f"{r['D']:+.3f}", 18, ink, 700, 'middle')
    for j, (name, color) in enumerate([('a', teal), ('b', orange)]):
        y0 = y - 18 + j*36
        p, q = r['probability'][j::2]
        text(206, y0+6, name, 18, color, 700)
        x, u = 290+p*410, 290+q*410
        line(x, y0, u, y0, color, 3)
        dot(x, y0, color, False)
        dot(u, y0, color, True)
        text(741, y0+6, f'{p*100:.1f} → {q*100:.1f}', 17, color)
        text(971, y0+6, f"{r['d'+name]:+.3f}", 17, color, 600, 'end')
line(30, 458, 1070, 458)
text(32, 490, 'Q2 and Q3 share the same two histories. Route b stays free in every comparison.', 16)
text(32, 516, 'The two histories are matched observations. Their difference does not isolate a single object.', 15, muted)
print('</svg>')

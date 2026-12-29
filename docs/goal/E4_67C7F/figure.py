"""Render directly from checked summaries. Redirect stdout to comparison.svg."""
from xml.sax.saxutils import escape
from recount import load, recount
from contextlib import redirect_stdout
import sys

with redirect_stdout(sys.stderr):
    recount()
cg, r, fb = [load(k+'.json')['stats'] for k in ('cg', 'summary', 'feedback')]
ink, mute, teal, rust, grid = '#15334a', '#476276', '#007566', '#ad4e27', '#dce6eb'


def label(x, y, text, size=16, color=ink, weight='normal', anchor='start'):
    print(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" '
          f'fill="{color}" text-anchor="{anchor}">{escape(text)}</text>')


def box(x, y, w, h, c):
    print(f'<rect x="{x}" y="{y}" width="{w:.2f}" height="{h}" rx="3" fill="{c}"/>')


def bar(x, y, width, v, m, text, color):
    box(x, y-10, width, 9, grid)
    box(x, y-10, width*v/m, 9, color)
    label(x+width+10, y, text, 15, color, 600)


print('<svg xmlns="http://www.w3.org/2000/svg" width="1140" height="640" '
      'viewBox="0 0 1140 640" font-family="DejaVu Sans, sans-serif">')
print('<title>C7-F. Predicting danger and finding historical evidence</title>')
box(0, 0, 1140, 640, '#fff')
label(32, 41, 'Can the same representation support both safety queries?', 26, ink, 700)
label(33, 70, 'LECS   /   C7-F     •     SafeMoveBench V11     /     23 development histories     /     11 related groups', 16, mute)
box(32, 92, 1076, 1, grid)
label(32, 124, 'A    Shared response field', 18, ink, 700)
label(298, 124, 'Risk Brier   ↓', 17, mute, 600)
label(584, 124, 'Mirror rank   / 55', 17, mute, 600)
label(861, 124, 'First hit   / 139', 17, mute, 600)
models = [('relation', 'Response code'), ('direct', 'Direct supervision'),
          ('wrong_edge', 'Shifted neighbor'), ('wrong_layer', 'Shifted layer pair'),
          ('concat', 'Concatenation'), ('geometry', 'Geometry'), ('c4', 'C4 joint')]
maxerr = max(.2, max(r['brier'][m]['macro'] for m, _ in models))
for j, (m, title) in enumerate(models):
    y = 160+32*j
    c = teal if j == 0 else rust if j in (1, 6) else mute
    label(33, y, title, 16, c, 600 if j == 0 else 400)
    err = r['brier'][m]['macro']
    bar(298, y, 168, err, maxerr, f'{err:.4f}', c)
    for x, key in [(584, 'rank'), (861, 'top')]:
        v = r[key][m]
        bar(x, y, 168, v['total'], v['n'], f"{v['total']:g}", c)
label(33, 383, 'Brier averages group means. Mirror ties count as half. A hit requires a measured penetration point.', 15, mute)
box(32, 402, 1076, 1, grid)
label(33, 434, 'B    Query resolution     /     first hits', 18, ink, 700)
label(598, 434, 'C    Two reads     /     hits after C4', 18, ink, 700)
for x, stats, names in [
    (33, cg['top'], [('CG','CG · 80 bins'), ('CG_8','CG · 8 bins'),
                     ('C_add_G','C + G · 80 bins'), ('C_add_G_8','C + G · 8 bins')]),
    (598, fb['two'], [('cg','CG'), ('cg_return','CG + feedback'),
                      ('cg_reverse','Reversed depth'), ('geo_return','Geometry + feedback')])]:
    for j, (m, title) in enumerate(names):
        y = 469+31*j
        v = stats[m]
        color = teal if j == 0 else mute
        label(x, y, title, 16, color)
        bar(x+193, y, 214, v['total'], v['n'], str(int(v['total'])), color)
box(32, 587, 1076, 1, grid)
label(33, 617, '139 blocked candidates   •   105 with historical support   •   18 supported C4 misses   •   No actions executed', 15, mute)
print('</svg>')

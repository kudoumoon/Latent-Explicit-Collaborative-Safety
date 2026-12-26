"""Rebuild the figure using the two sealed tables."""
from pathlib import Path
import json

root = Path(__file__).parent
u = json.loads((root/'summary.json').read_text())['budgets']['390']['methods']
p = json.loads((root/'audit.json').read_text())['panel']
ink, sub, dark, teal, gold = '#132D45', '#455E73', '#4F6B8A', '#00756A', '#BA521A'
light = '#DAE2E9'


def text(x, y, s, size=16, color=ink, weight=400, anchor='start'):
    print(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" fill="{color}" '
          f'font-weight="{weight}">{s}</text>')


def rect(x, y, w, h, c):
    print(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{c}"/>')


print('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1120 515" width="1120" height="515" '
      'font-family="DejaVu Sans, Arial, sans-serif">')
print('<title>Historical evidence retention and current verification on SafeMoveBench V11</title>')
rect(0, 0, 1120, 515, '#FFFFFF')
text(34, 37, 'LECS   /   E4.67-C8-G     •     V11 development histories', 16, teal, 700)
text(34, 75, 'Which retained evidence can change a decision?', 28, ink, 700)
rect(34, 94, 1050, 2, light)
text(34, 131, 'A    Historical evidence', 21, ink, 700)
text(34, 156, '105 blocked actions had an old witness. Budget of 390 blocks.', 15, sub)
for x, color, lab in [(36, teal, 'Located'), (155, dark, 'Retained but missed'), (370, light, 'Lost')]:
    rect(x, 178, 15, 15, color)
    text(x+22, 191, lab, 14, sub)
text(580, 191, 'Hit / kept', 14, sub, 700, 'end')
labels = [('recent', 'Recent'), ('near', 'Nearest'), ('diverse', 'Multi-view'), ('geo', 'Geometry'),
          ('joint', 'Geometry + H'), ('shift', 'Shifted H')]
for i, (key, label) in enumerate(labels):
    a = u[key]['block']
    kept, hit = a['kept'], a['hit']
    y = 224+i*40
    text(35, y+4, label, 16, ink, 700 if key == 'joint' else 400)
    for value, col in [(105, light), (kept, dark), (hit, teal)]:
        rect(166, y-12, value*3.05, 20, col)
    text(578, y+4, f'{hit} / {kept}', 16, ink, 700, 'end')
rect(605, 115, 1, 330, light)
text(628, 131, 'B    Unresolved by V3', 21, ink, 700)
text(628, 156, '48 blocked actions. One dot per action.', 15, sub)
a, b = p['unresolved'], p['recoverable']
both = b['supported']
counts = [a['no_history']-b['no_history'], a['history_only'], b['no_history'], both]
assert sum(counts) == a['n'] == 48
colors = [light, dark, teal, gold]
cols = [c for count, c in zip(counts, colors) for _ in range(count)]
for i, col in enumerate(cols):
    print(f'<circle cx="{641+i%8*25}" cy="{202+i//8*29}" r="9.5" fill="{col}"/>')
for i, (label, count) in enumerate(zip(['Neither', 'History only', 'Current only', 'Both'], counts)):
    y = 206+43*i
    rect(849, y-13, 14, 14, colors[i])
    text(874, y, label, 16)
    text(1071, y, str(count), 17, ink, 700, 'end')
text(628, 394, 'Only one action met both evidence requirements.', 16, gold, 700)
text(628, 421, 'The joint policy retained 51 of its 52 witness blocks.', 15, sub)
text(628, 442, 'Neither of its two proposals contained a witness.', 15, sub)
rect(34, 463, 1050, 1, light)
text(34, 492, 'Frozen V3 released no actions. Additional rejections resolve uncertainty without correcting a false release.', 15, sub)
print('</svg>')

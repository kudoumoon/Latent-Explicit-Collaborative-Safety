"""Render the published soft-target confusion tables for verified penetration pixels."""
import json
from pathlib import Path

data = json.loads(Path(__file__).with_name('summary.json').read_bytes())['depth']['witness']
ink, muted = '#112d47', '#4a6278'


def text(x, y, s, size=16, color=ink, bold=False, align='start'):
    print(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" '
          f'font-weight="{700 if bold else 400}" text-anchor="{align}">{s}</text>')


def box(x, y, w, h, color, diag=False):
    extra = ' stroke="#be5f22" stroke-width="2.3"' if diag else ''
    print(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="3" fill="{color}"{extra}/>')


def tint(x):
    rgb = [round(a+(b-a)*x) for a, b in zip([241, 246, 248], [0, 95, 99])]
    return '#%02x%02x%02x' % tuple(rgb)


print('<svg xmlns="http://www.w3.org/2000/svg" width="1120" height="666" '
      'viewBox="0 0 1120 666" font-family="DejaVu Sans, sans-serif">')
print('<title>Eight-channel peaks versus observed depth at verified penetration pixels</title>')
box(0, 0, 1120, 666, 'white')
text(32, 34, 'E4.67-C8-D     /     Frozen readouts     /     V11 development histories', 15, muted, True)
text(32, 75, 'Where does each readout place its highest response?', 28, ink, True)
text(32, 110, 'Rows show measured camera depth. Columns show the predicted bin. Each nonempty row sums to 100% before rounding.', 16)
for k, (method, title) in enumerate([('original', 'C4   ·   Risk and evidence training'),
                                     ('C2_H', 'C2   ·   Direct depth training')]):
    left = 30 + 549*k
    r = data['methods'][method]
    text(left, 156, title, 20, ink, True)
    text(left, 184, f"Bin-balanced match   {r['balanced']:.1%}     /     Address mean   {r['address']:.1%}", 15, muted)
    text(left, 225, 'Depth (m)', 14, muted, True)
    for i in range(8):
        text(left+117+52*i, 225, str(i+1), 15, muted, True, 'middle')
    for i, row in enumerate(r['matrix']):
        y = 238+41*i
        text(left, y+24, f'{i/2:g}–{(i+1)/2:g}', 15, muted)
        for j, v in enumerate(row):
            x = left+92+52*j
            f = v/sum(row) if sum(row) else None
            box(x, y, 49, 38, tint(f) if f is not None else '#e5e7eb', i == j)
            text(x+24.5, y+24, f'{f*100:.0f}' if f is not None else '–', 14,
                 'white' if f is not None and f > .56 else ink, i == j, 'middle')
text(32, 604, f"Orange outlines mark agreement. {data['valid']:,} addresses with in-range penetration pixels. Bins span 0–4 m in 0.5 m steps.", 15)
text(32, 635, 'Ties split the vote. Each address contributes one unit of mass. The two readouts have different training objectives.', 15, muted)
print('</svg>')

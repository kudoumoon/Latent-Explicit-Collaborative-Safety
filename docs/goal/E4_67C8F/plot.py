"""Visual comparison of fixed-budget retrieval, using the published aggregate."""
from recount import check, read

r = read()
check(r)
tab = r['results']['two']
ink, grey, teal, amber = '#132d46', '#455e73', '#006e67', '#aa451c'


def text(x, y, s, size=15, color=ink, bold=False, align='start'):
    print(f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" text-anchor="{align}" '
          f'font-weight="{700 if bold else 400}">{s}</text>')


def rect(x, y, w, h, color):
    print(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="3" fill="{color}"/>')


print('<svg xmlns="http://www.w3.org/2000/svg" width="1120" height="610" '
      'viewBox="0 0 1120 610" font-family="DejaVu Sans, sans-serif">')
print('<title>Historical evidence available and selected by each readout</title>')
rect(0, 0, 1120, 610, '#ffffff')
text(30, 31, 'LECS   /   E4.67-C8-F   /   SafeMoveBench V11 development histories', 15, grey, True)
text(30, 74, 'The main difference appears before physical review', 29, ink, True)
text(30, 105, '139 blocked actions. Up to two historical depth summaries per action, followed by one detailed check.', 17)
rect(30, 135, 16, 15, teal)
text(55, 148, 'Evidence at selected block', 15, grey)
rect(298, 135, 16, 15, '#dd9d63')
text(323, 148, 'Evidence only at unselected block', 15, grey)
text(925, 148, 'Hit / Pool', 15, grey, True, 'middle')
text(1042, 148, 'Missed alarms¹', 14, grey, True, 'middle')
for i, (name, title) in enumerate([('joint','C4 joint'), ('geom','C4 geometry'),
                                  ('cover','Ray coverage'), ('shift','Spatially shifted H'),
                                  ('h_only','C4 without G'), ('C2_CG', 'C2 attention + camera'),
                                  ('C2_G','C2 camera'), ('mix', 'C4 first + C2-CG')]):
    a = tab[name]['block']
    h, n = a['hit'], a['any']
    y = 170+39*i
    text(30, y+17, title, 15, ink, i < 2)
    rect(235, y, 630, 21, '#edf2f5')
    rect(235, y, 6*n, 21, '#dd9d63')
    rect(235, y, 6*h, 21, teal)
    text(925, y+17, f'{h} / {n}', 16, ink, True, 'middle')
    text(1042, y+17, f"{tab[name]['silent']['hit']} / 92", 15, ink, False, 'middle')
rect(30, 491, 1056, 48, '#e9f5f2')
a, b = (tab[k]['block'] for k in ('joint', 'geom'))
p, q = a['any']-b['any'], a['hit']-b['hit']
text(48, 522, f'C4 joint vs geometry    ·    {p} more pools with evidence    ·    {q-p} fewer selection error    ·    {q} net gains', 18, teal, True)
text(30, 566, 'The bar ends at 105, the number of blocked actions with any direct witness in the sampled history.', 15, grey)
text(30, 592, '¹ Historical hits among 92 blocked actions with no original C4 alarm. No action was executed.', 15, grey)
print('</svg>')

"""Plot the matched-pair and shortlist audits, using the archived tables only."""
from recount import read, check

r, audit = read()
check(r, audit)
ink, slate, teal, amber = '#132d46', '#496179', '#00786d', '#b14e1c'


def label(x, y, val, size=15, color=ink, bold=False, anchor='start'):
    print(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" '
          f'font-weight="{700 if bold else 400}" text-anchor="{anchor}">{val}</text>')


def line(x1, y1, x2, y2, color, width):
    print(f'<line x1="{x1:.3f}" y1="{y1}" x2="{x2:.3f}" y2="{y2}" stroke="{color}" '
          f'stroke-width="{width}" stroke-linecap="round"/>')


def dot(x, y, color, rad=5):
    print(f'<circle cx="{x:.3f}" cy="{y}" r="{rad}" fill="{color}"/>')


print('<svg xmlns="http://www.w3.org/2000/svg" width="1120" height="610" '
      'viewBox="0 0 1120 610" font-family="DejaVu Sans, sans-serif">')
print('<title>Matched addresses and single-address physical verification</title>')
print('<rect width="1120" height="610" fill="white"/>')
label(32, 35, 'LECS    /    E4.67-C8-E    /    SafeMoveBench V11 development histories', 15, slate, True)
label(32, 79, 'Where is the physical evidence for an action?', 31, ink, True)
label(32, 112, 'A. Same history, action, time slot and ray counts', 19, ink, True)
label(32, 141, 'Win rate for a block with penetration evidence. Points are group means. Lines show the range after omitting one group.', 15, slate)
for v in range(40, 81, 10):
    x = 295+16*(v-40)
    line(x, 162, x, 291, '#8aa2ae' if v == 50 else '#e1e9ef', 1.5)
    label(x, 313, str(v)+'%', 13, slate, anchor='middle')
for i, (k, name) in enumerate([('H', 'Aligned hidden state'), ('G', 'Camera component'),
                               ('shift', 'Shifted hidden state')]):
    entry = r['matched']['methods'][k]
    y = 184+43*i
    color = (teal, ink, amber)[i]
    label(32, y+5, name, 16, ink, True)
    lo, hi = [a[0] for a in entry['leave']]
    line(295+1600*(lo-.4), y, 295+1600*(hi-.4), y, color, 3)
    rate = entry['macro'][0]
    dot(295+1600*(rate-.4), y, color, 6)
    label(1050, y+5, f'{rate:.2%}', 17, color, True, 'end')
line(32, 336, 1088, 336, '#dae4ec', 1)
label(32, 370, 'B. One detailed check after reading at most two depth summaries', 19, ink, True)
label(32, 398, 'Hits among 139 blocked actions. The last column shows the ceiling if both shortlisted blocks are checked.', 15, slate)
cols = [('first', 'Original'), ('middle', 'Bin 2'), ('coarse', '8 bins'), ('fine', '80 bins'), ('max', 'Ceiling')]
for j, (k, title) in enumerate(cols):
    x = 361+157*j
    label(x, 437, title, 15, slate, True, 'middle')
    for i, key in enumerate(('c4', 'cg')):
        data = r['physical'][key]['BLOCK']
        hits = data['any_hit'] if k == 'max' else data['methods'][k]['hit']
        y = 478+50*i
        if j == 0:
            label(32, y, ('C4 top two', 'C4 + C2-CG')[i], 16, ink, True)
        if k == 'fine':
            print(f'<rect x="{x-52}" y="{y-28}" width="104" height="39" rx="7" fill="#d9f1ec"/>')
        label(x, y, str(hits), 21, teal if k == 'fine' else (slate if k == 'max' else ink), True, 'middle')
label(32, 582, 'A covers 3,959 matched evidence addresses in 91 actions. B measures historical evidence retrieval only.', 15, slate)
print('</svg>')

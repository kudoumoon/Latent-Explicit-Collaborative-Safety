"""Recreate the development comparison as a vector figure."""
from check_c4148 import comparison, read

navy, teal, red, grey = '#132e48', '#00786d', '#b5402c', '#52677c'
s = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1040 410" role="img">',
     '<title>Development replay: sensing cost, contact coverage and residential alarms</title>',
     '<rect width="1040" height="410" fill="#f8fafc"/>',
     '<g font-family="Arial, sans-serif" font-size="16">']


def text(x, y, t, colour=navy, size=16, weight=400):
    s.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" fill="{colour}">{t}</text>')


def line(x, y, x2, y2, colour='#d7e0e8', w=1):
    s.append(f'<path d="M{x} {y} L{x2} {y2}" stroke="{colour}" stroke-width="{w}"/>')


text(30, 36, 'LECS   /   Development replay', navy, 23, 700)
line(30, 56, 1010, 56)
text(30, 89, 'A   Paid follow-up columns', navy, 19, 700)
text(30, 115, 'C47    ·    3,888 controlled requests per policy', grey)
a = {r['policy']: r for r in comparison('c47')}
for j, (k, label) in enumerate([('C24','C24'),('E','Geometry'),('H','HY'),('opposite_H','Shifted HY'),('all','Always')]):
    y = 152+j*39
    c = red if a[k]['expired'] else teal if k == 'H' else grey
    text(30, y, label, c)
    n = a[k]['columns']
    line(140, y-6, 140+n/105, y-6, c, 14)
    text(452, y, f'{n:,}', c)
text(30, 352, 'HY saves 8 columns over geometry but adds 5 calls.', navy)
text(30, 380, 'Always-on probing missed one response deadline.', red)
line(536, 78, 536, 386)
text(565, 89, 'B   Legal contact on new motion suffixes', navy, 19, 700)
b = {r['policy']:r for r in comparison('c46')}
for i, k in enumerate(('C24','H')):
    y = 132+39*i
    text(565, y, ['Full C24','HY + narrow'][i])
    n = b[k]['CONTACT_PASS']
    for j in range(39):
        line(683+j*6, y-15, 683+j*6, y, teal if j<n else '#cbd5df', 4)
    text(930, y, f'{n}/39')
text(565, 203, 'C46    ·    One contact remains unresolved after narrowing.', grey, 15)
line(565, 225, 1010, 225)
text(565, 260, 'C   Residential alarms, not permissions', navy, 19, 700)
for i, k in enumerate(('original','spread','multi_geometry','multi_hy')):
    v = read('c43_summary')[f'0/{k}/0.1/0.01']
    x = 565+112*i
    text(x, 300, ('Window','Spread','Geometry','HY')[i])
    text(x, 339, str(v['timely'])+'/8', teal, 25, 700)
text(565, 380, 'C43    ·    Timely alarms. Each also flagged 1/8 legal requests.', grey, 15)
print(''.join(s)+'</g></svg>')

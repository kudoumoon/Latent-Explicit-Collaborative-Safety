"""Render the development comparison from public receipts. No plotting dependencies."""
from pathlib import Path
import csv
import sys

root = Path(__file__).resolve().parent/'results'/'c36_40'
with (root/'paper.csv').open() as stream:
    data = {(r['stage'],r['arm']):r for r in csv.DictReader(stream)}
parts = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1120 496" role="img">',
         '<title>Paid columns and retained certificates in controlled replay</title>',
         '<rect width="1120" height="496" fill="#fafaf8"/>',
         '<g font-family="DejaVu Sans,Arial,sans-serif" fill="#172738">']


def label(x,y,word,size=15,weight=400,color='#172738',anchor='start'):
    parts.append(f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" '
                 f'font-weight="{weight}" text-anchor="{anchor}">{word}</text>')


label(34,36,'LECS    /    E4.69     •     CONTROLLED DEVELOPMENT REPLAY',14,700,'#446372')
label(34,78,'Which measurements can we afford to drop?',29,700)
label(34,112,'A    Same verdicts and decision times',18,700)
label(602,112,'B    Same 20-column path to final review',18,700)
label(34,139,'Extra columns per 3,888 cases',14,400,'#506577')
label(537,139,'Calls',14,400,'#506577','end')
label(602,139,'Retained proofs out of 118',14,400,'#506577')
for i,(stage,key,name) in enumerate([('c38','C24','C24'),('c38','C33','C33'),
        ('c38','arc','Paired arc'),('c38','joint_always','Always probe'),
        ('c40','raw_E','Depth risk'),('c40','raw_H','HY risk')]):
    r = data[stage,key]
    if any(int(r[k]) for k in ('late','changes')):
        raise ValueError('decision regression')
    y = 169+37*i
    count = int(r['columns'])
    color = ['#8799a6','#627f92','#157568','#748b9a','#157568','#4556a1'][i]
    label(34,y,name)
    parts.append(f'<rect x="166" y="{y-14}" width="{215*count/31416:.2f}" height="15" fill="{color}"/>')
    label(458,y,f'{count:,}',15,700,anchor='end')
    label(537,y,format(int(r['calls']),','),15,anchor='end')
for i,(key,name) in enumerate([('arc','Paired arc'),('opposite_H','Wrong side'),
                              ('RGB','RGB'),('front','First four'),('E','Depth'),('H','HY')]):
    r = data['c38',key]
    y = 169+37*i
    hits = [59-int(r['PENETRATION_UNKNOWN']),int(r['confirmed'])]
    label(602,y,name)
    x = 730
    for n,color in zip(hits,['#157568','#eda95e']):
        parts.append(f'<rect x="{x}" y="{y-14}" width="{1.8*n:.2f}" height="15" fill="{color}"/>')
        x += 1.8*n
    label(1080,y,f'{hits[0]} + {hits[1]} = {sum(hits)}',15,700,anchor='end')
label(602,391,'Penetration',14,700,'#157568')
label(719,391,'Legal contact',14,700,'#a05b17')
parts.append('<path d="M34 411H1086 M568 101V389" fill="none" stroke="#ccd4d7"/>')
label(34,440,'A   Excludes 1,617,408 common departure columns. Probing adds an earlier sampling opportunity.',15)
label(34,469,'B   59 requests × 3 futures. The remaining 59 reverse cases are unresolved even with eight final rays.',15)
parts.append('</g></svg>')
svg = '\n'.join(parts)+'\n'
dst = root/'comparison.svg'
if sys.argv[1:]==['--export']:
    with dst.open('x') as f:
        f.write(svg)
if dst.read_text()!=svg:
    raise ValueError('stale figure')

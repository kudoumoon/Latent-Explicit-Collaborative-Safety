"""Explicit verification of the selected action. No score enters the physical call."""
import json
from pathlib import Path
import sys

from wms.coordination import decide
from wms.direct_recall import first
from wms.static_prefix import StaticPrefix
from wms.v4 import Proof
from .window import checked,require

ROOT = Path('docs/goal/E4_69/results')


def read(path):
    file = ROOT/path
    pins = json.loads((ROOT/('c64' if path.startswith('c64') else 'c63')/'jobs.json').read_bytes())
    return json.loads(checked(file.read_bytes(),pins['sha256'][str(file)]))


def select(book):
    groups = [[] for _ in book['batch']]
    orders = []
    for pos,row in enumerate(book['single']):
        i,s,j = row['i'],row['side'],row['j']
        r = book['batch'][i]
        require(r['passed'][s][j],'prior')
        groups[i].append(pos)
        h,center,rgb = (row['cols'][k] for k in ('H','center','RGB'))
        orders.append(dict(i=i,n=r['history'],s=s,j=j,plans=dict(
            H=[h],center=[center],RGB=[rgb],both=list(dict.fromkeys([center,h])))))
    ranks = []
    for i,group in enumerate(groups):
        r = book['batch'][i]
        rank = {}
        for arm in ('H','E','longest','opposite_H'):
            seq = sorted(group,key=lambda p:(-orders[p]['j'],orders[p]['s']))
            values = [(orders[p]['j']/2 if arm=='longest' else
                       r['risk'][arm][orders[p]['s']][orders[p]['j']]) for p in seq]
            pos = seq[first(values)]
            p = orders[pos]
            require([p['s'],p['j']]==r['choices'][arm+'/center'][:2],'priority mismatch')
            rank[arm] = pos
        ranks.append(rank)
    return orders,ranks


def verify(tag, row, x):
    j,s = x['j'],x['s']
    require(row['i']==x['n'] and row['side']==s and row['base'][j]=='PASS','receipt binding')
    key = f"{tag}/{row['i']}/{s}/{j}"
    result = {}
    for arm,cols in x['plans'].items():
        hit = []
        for k in cols:
            scan = row['scans'][k]
            version = f"{key}/{row['tiles'][k]}"
            z = scan['start']
            witness = StaticPrefix(version,float('inf') if z is None else z,scan['pixel'])
            support = witness.supports(version,(.4,.6,.8)[j],applicable=True)
            require(support==scan['hit'][j],'physical disagreement')
            if support:
                hit.append(k)
        verdict = decide(key,Proof(key,'REJECT' if hit else 'PASS','intrusion' if hit else 'prior'),
                         timely=True)
        result[arm] = dict(hit=hit,state=verdict.state)
    return result


def run(tag):
    book = read(f'c64/{tag}_schedule.json')
    orders,ranks = select(book)
    receipts = read(f'c61/{tag}.json')['rows']
    for x in orders:
        row = receipts[2*x['i']+x['s']]
        require(book['batch'][x['i']]['tiles'][x['s']]==row['tiles'],'wrong slate')
        x['results'] = verify(tag,row,x)
        x['truth'] = row['truth'][x['j']]
        require(x['truth']=='PENETRATION' or all(
            r['state']=='PASS' for r in x['results'].values()),'wrong refusal')
    return dict(orders=orders,ranks=ranks)


if __name__=='__main__':
    with (Path(sys.argv[1])/'slate.json').open('x') as f:
        json.dump({tag:run(tag) for tag in ('c4','c5')},f,separators=(',',':'))

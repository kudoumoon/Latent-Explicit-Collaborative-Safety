"""C64. Priority on a slate, versus the user's own intervention, separately."""
import json
from pathlib import Path
import sys

import numpy as np

from wms.action_budget import priority, probe
from wms.static_prefix import StaticPrefix
from wms.coordination import decide
from wms.v4 import Proof
from .t3_prefix import tr, PARENT, read, physical_scope, nominate
from .t3_sparse import requests
from .window import checked, require

SOURCES = ('E','H','RGB','opposite_H')
LOC = ('center','H','RGB','shifted')
ROOT = Path('docs/goal/E4_69/results')


def history(tag, n, a, q, i):
    permitted = a['base'][i]=='PASS'
    risk = {m:q[m+'_risk'][i] for m in SOURCES}
    conflict = (a['old'][i]>0).any(1)
    require(all(np.all(np.diff(x,axis=1)>=0) for x in risk.values()),'prefix monotonicity')
    require(np.array_equal(q['H_request'][i], permitted & (conflict | (risk['H']>=.5))), 'gate')
    wide = int(a['wide'][i])
    sparse = int(a['old'][i,:,4,-1].argmin())
    side = np.broadcast_to(np.arange(2)[:,None],(2,3))
    scores = dict(**risk, longest=np.zeros((2,3)), conflict=conflict.astype(float),
                  sparse=(side==sparse).astype(float), wide=(side==wide).astype(float))
    choices = {}
    def address(s,mask,loc):
        scope = physical_scope(f'{tag}/{n}/{s}',a['ids'][i,s],a['low'][i,s],mask)
        h = a['H'][i,s]
        signal = dict(center=np.zeros(9),H=h,RGB=a['RGB'][i,s],
                      shifted=np.roll(h.reshape(3,3),1,1).ravel())
        return nominate(scope,signal[loc])
    ties = {}
    for name,x in scores.items():
        best = priority(x,permitted)
        if best is None:
            continue
        s,j = best
        ties[name] = int((permitted & (x==x[s,j])).sum())
        for loc in LOC:
            col = address(s,np.arange(3)==j,loc)
            choices[name+'/'+loc] = [s,j,col]
    if choices:
        totals = (q['H_tile'][i]*permitted[:,None,:]).sum(-1)
        s,k = map(int,np.unravel_index(totals.argmax(), totals.shape))
        choices['C17'] = [s,None,k]
        choices['C16_RGB'] = [wide,None,address(wide,permitted[wide],'RGB')]
        choices['sparse_anchor'] = [sparse,None,4]
    return dict(history=n,passed=permitted.tolist(),choices=choices,tiles=a['ids'][i].tolist(),
                risk={m:v.tolist() for m,v in risk.items()},conflict=conflict.tolist(),ties=ties)


def plans(folder,tag):
    c5 = tag=='c5'
    src = folder/'E4_67C17_intent'/('run_20261228_054833_927269' if c5 else 'run_20261228_055239_631813')
    manifest = tr.check(src,PARENT if c5 else 'ec09731bab70bde3fbe736e07c0fef46422ae696f5fa4ba4ee11782365012acf')
    a = read(src/'observed.npz',manifest['observed'],'base','ids','old','low','wide','H','RGB',
             *(() if c5 else ('i',)))
    q = read(src/'requests.npz',manifest['requests'],'H_request','H_alert','H_rank','H_tile',
             *(m+'_risk' for m in SOURCES))
    batch = [history(tag,i if c5 else int(a['i'][i]),a,q,i) for i in range(len(a['base']))]
    return dict(batch=batch,single=requests(a,q))


def original(name):
    pins = json.loads((ROOT/'c63/jobs.json').read_bytes())['sha256']
    file = ROOT/(name+'.json')
    return json.loads(checked(file.read_bytes(),pins[str(file)]))


def batch_score(tag, batch):
    rows = original('c61/'+tag)['rows']
    require(len(rows)==2*len(batch),'slates')
    ledger = []
    for i,record in enumerate(batch):
        pair = rows[2*i:2*i+2]
        for s,row in enumerate(pair):
            require((row['i'],row['side'],row['tiles'])==(record['history'],s,record['tiles'][s])
                    and [p=='PASS' for p in row['base']]==record['passed'][s],'binding')
        results = {}
        for name,(s,j,k) in record['choices'].items():
            row = pair[s]
            scope = f"{tag}/{record['history']}/{s}/{row['tiles'][k]}/8"
            paid = row['scans'][k]
            cert = StaticPrefix(scope,np.inf if paid['start'] is None else paid['start'],paid['pixel'])
            changed = []
            for m,length in enumerate((.4,.6,.8)):
                if row['base'][m]!='PASS':
                    continue
                hit = cert.supports(scope,length,applicable=True)
                key = f'{scope}/{m}'
                answer = decide(key,Proof(key,'REJECT' if hit else 'PASS','local' if hit else 'prior'),
                                timely=True)
                require(hit==paid['hit'][m] and (not hit or row['truth'][m]=='PENETRATION'),
                        'invalid physical update')
                if answer.state=='REJECT':
                    changed.append(m)
            results[name] = changed
        ledger.append(results)
    return ledger


def tariffs(record, order):
    s,j = order['side'],order['j']
    modes = {m:x[s][j]>=.5 for m,x in record['risk'].items()}
    modes.update(reverse=not modes['H'],conflict=record['conflict'][s][j],always=True,
                 dense=False,half=False)
    for gate,split in modes.items():
        for loc in (*LOC,'C17'):
            yield gate+'/'+loc,order['cols'][loc],split,gate=='half'
    rgb = order['cols']['RGB']
    yield 'C63',(order['cols']['H'] if order['trigger'] else rgb if rgb!=4 else None),False,False


def single_score(tag,book):
    source = original(f'c62/{tag}_sparse')
    ledgers = {}
    for pos,(order,row) in enumerate(zip(book['single'],source,strict=True)):
        record = book['batch'][order['i']]
        require(record['history']==row['history'] and all(v==row[k] for k,v in order.items()),
                'single request mismatch')
        for arm,k,split,half in tariffs(record,order):
            # Per phase, per parity: charge requests, calls, pixels, fixes, early fixes.
            if arm not in ledgers:
                ledgers[arm] = [[0,0,0,[],[]] for _ in range(32)]
            if k is None:
                continue
            for trial,points in enumerate(ledgers[arm]):
                phase,parity = divmod(trial,2)
                def fetch(batch):
                    return sum(row['hits'][str(k)][phase][b] for b in batch)
                receipt = probe(fetch,split,parity,half_only=half)
                hit = receipt[-1][1]>0
                if not half:
                    require(hit == bool(fetch((0,1))), 'split loss')
                points[0] += 1
                points[1] += len(receipt)
                points[2] += sum(len(side)*32 for side,_ in receipt)
                if hit:
                    require(row['truth']=='PENETRATION','wrong refusal')
                    points[3].append(pos)
                    if split and len(receipt)==1:
                        points[4].append(pos)
    return ledgers


if __name__=='__main__':
    out,folder = map(Path,sys.argv[1:])
    for tag in ('c5','c4'):
        file = out/(tag+'_schedule.json')
        with file.open('x') as f:
            json.dump(plans(folder,tag),f,allow_nan=False,separators=(',',':'))
        book = json.loads(file.read_bytes())
        with (out/(tag+'_ledger.json')).open('x') as f:
            json.dump(dict(batch=batch_score(tag,book['batch']),single=single_score(tag,book)),
                      f,allow_nan=False,separators=(',',':'))
        print(tag,len(book['batch']),len(book['single']),flush=True)

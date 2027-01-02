"""Standard library audit for C64. Physical depth re-extraction needs the private bank."""
from collections import Counter
from pathlib import Path
import hashlib
import json

ROOT = Path(__file__).resolve().parents[3]
DIR = Path(__file__).parent / 'results'


def read(name):
    return json.loads((DIR/(name+'.json')).read_bytes())


def check(a,b):
    if a!=b:
        raise ValueError((a,b))


def home():
    records = read('c64/home')
    prior = {x['i']:x for x in read('c54/panel')}
    check(len(records),704)
    for width in (40,8):
        for fb in (True,False):
            data = {}
            for x in records:
                if x['width']!=width or x['feedback']!=fb:
                    continue
                key = x['arm'],x['i']
                check(key in data,False)
                data[key] = x
                ref = prior[x['i']]
                check(x['truth'],ref['truth'])
                check(x['timely'],x['tick'] in ref['full_timely'])
                check(x['columns'],width*len(x['trace']))
                check(len(x['trace']), x['tick'] or 17)
                check(x['quota'],int(8*x['risk']+.5))
                for paid,aimed,state in x['trace']:
                    check((len(set(paid)),len(paid)),(8,8))
                    check(set(aimed)<=set(paid) and len(aimed)<=x['quota'],True)
                    if state:
                        check(fb and state in ('possible','supported'),True)
                check(bool(x['ref']),bool(x['tick']))
                if x['tick']:
                    check(x['ref']['t'],x['tick'])
                    check(x['tick'] in ref['full_pairs'],True)
            for arm in ('HH','GG','GH','HG','4G','4H','8G','8H','XX','RH','0G'):
                panel = [data[arm,i] for i in prior]
                print(width,fb,arm,'timely, false, columns, directed, repeated',
                      sum(x['timely'] for x in panel),
                      sum(bool(x['tick']) and x['truth']=='FREE' for x in panel),
                      sum(x['columns'] for x in panel),
                      sum(len(t[1]) for x in panel for t in x['trace']),
                      Counter(t[2] for x in panel for t in x['trace'] if t[2]))
            if width==40 and fb:
                check([i for i in prior if data['HH',i]['timely']],[20,23,27,35,36])
                for arm in ('GG','GH','HG','4H','RH'):
                    changed = {}
                    for i in prior:
                        x,y = data['HH',i],data[arm,i]
                        check(x['timely'],y['timely'])
                        n = sum(set(a[0])!=set(b[0]) for a,b in zip(x['trace'],y['trace']))
                        if n:
                            changed[i] = n
                    print(arm,'vs HH changed paid sets',changed)
                    if arm in ('GH','RH'):
                        check(changed,{22:17})


def audit(tag):
    book = read('c64/'+tag+'_schedule')
    ledger = read('c64/'+tag+'_ledger')
    pairs = read('c61/'+tag)['rows']
    sparse = read('c62/'+tag+'_sparse')
    panel = book['batch']
    check(len(panel)*2,len(pairs))
    check(len(book['single']),len(sparse))
    stats = Counter()
    for r,b in zip(panel,ledger['batch'],strict=True):
        check(set(r['choices']),set(b))
        for key,(s,j,k) in r['choices'].items():
            addr = pairs[2*stats['n']+s]
            check((addr['i'],addr['side'],addr['tiles']),(r['history'],s,r['tiles'][s]))
            rule = key.split('/')[0]
            if rule in r['risk']:
                selected = max(((u,v) for u in range(2) for v in range(3) if r['passed'][u][v]),
                               key=lambda a:(r['risk'][rule][a[0]][a[1]],a[1],-a[0]))
                check(selected,(s,j))
            start = addr['scans'][k]['start']
            hits = [m for m,l in enumerate((.4,.6,.8)) if addr['base'][m]=='PASS'
                    and start is not None and l>start]
            check(b[key],hits)
            check(all(addr['truth'][m]=='PENETRATION' for m in hits),True)
            stats[key] += len(hits)
            if j is not None:
                stats[key+' direct'] += int(j in hits)
        stats['n'] += 1
    print(tag,'slate',dict(sorted(stats.items())))
    for key,group in ledger['single'].items():
        check(len(group),32)
        for trial,(asked,calls,pixels,corrected,early) in enumerate(group):
            phase,side = divmod(trial,2)
            count = spent = samples = 0
            hits,stops = [],[]
            for idx,(r,row) in enumerate(zip(book['single'],sparse,strict=True)):
                check(all(row[k]==v for k,v in r.items()),True)
                i,s,j = r['i'],r['side'],r['j']
                meta = panel[i]
                check(meta['history'],row['history'])
                if key=='C63':
                    gate,loc = 'dense','H' if r['trigger'] else 'RGB'
                    if not r['trigger'] and r['cols']['RGB']==4:
                        continue
                else:
                    gate,loc = key.split('/')
                col = r['cols'][loc]
                counts = row['hits'][str(col)][phase]
                split = (meta['risk'][gate][s][j]>=.5 if gate in meta['risk'] else
                         {'always':True,'half':False,'dense':False,
                          'reverse':meta['risk']['H'][s][j]<.5,'conflict':meta['conflict'][s][j]}[gate])
                count += 1
                spent += 1 + int(split and not counts[side])
                if split and counts[side]:
                    stops.append(idx)
                samples += 32 if gate=='half' or (split and counts[side]) else 64
                if counts[side] or (gate!='half' and sum(counts)):
                    check(row['truth'],'PENETRATION')
                    hits.append(idx)
            check((asked,calls,pixels,corrected,early),(count,spent,samples,hits,stops))
        print(tag,key,'calls, pixels, corrected',sorted(set((r[1],r[2],len(r[3])) for r in group)))


def gates(tag):
    book = read('c64/'+tag+'_schedule')
    samples = read('c62/'+tag+'_sparse')
    results = read('c64/requests')[tag]
    check(len(results),42)
    for name,ledger in results.items():
        orders = {}
        for k,x in enumerate(book['single']):
            b = book['batch'][x['i']]
            s,j = x['side'],x['j']
            if name=='C63':
                if x['trigger'] or x['cols']['RGB']!=4:
                    orders[k] = 'H' if x['trigger'] else 'RGB'
            elif name=='full':
                orders[k] = None
            else:
                flag,r,m = name.split('/')
                if ((flag=='1' and b['conflict'][s][j])
                        or (r!='off' and b['risk'][r][s][j]>=.5)
                        or (m!='off' and x['cols'][m]!=4)):
                    orders[k] = None
        check(ledger['buy'],list(orders))
        for key,truth in ledger['proof'].items():
            size,loc = key.split('/')
            hits = {}
            for i,route in orders.items():
                x = samples[i]
                block = x['hits'][str(x['cols'][route or loc])]
                bits = ''.join(str(int(v>0)) for pair in block
                               for v in (pair if size=='32' else [max(pair)]))
                if '1' in bits:
                    check(x['truth'],'PENETRATION')
                    hits[str(i)] = bits
            check(hits,truth)
        for addr in ('32/routed',) if name=='C63' else ('32/H','32/RGB'):
            masks = ledger['proof'][addr]
            counts = [sum(bits[i]=='1' for bits in masks.values()) for i in range(32)]
            print(tag,name,addr,len(orders),min(counts),max(counts))
    check(results['1/H/H'],results['1/off/H'])
    check(results['1/H/RGB'],results['1/E/RGB'])
    for drop in ('1/off/RGB','1/H/off'):
        gain = set(results['1/H/RGB']['proof']['64/RGB'])-set(results[drop]['proof']['64/RGB'])
        print(tag,drop,'misses',sorted((samples[int(i)]['history'],samples[int(i)]['side'],
                                         samples[int(i)]['j']) for i in gain))


if __name__=='__main__':
    manifest = read('c64/jobs')
    for file,pin in manifest['sha256'].items():
        check(hashlib.sha256((ROOT/file).read_bytes()).hexdigest(),pin)
    for job in manifest['runs']:
        check(job['exit'],0)
    home()
    for panel in ('c4','c5'):
        audit(panel)
        gates(panel)
    print('C64 public checks OK')

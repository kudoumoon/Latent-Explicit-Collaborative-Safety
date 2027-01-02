"""Recompute T3 C58–C63 development counts with Python >=3.10 and no private assets."""
from collections import Counter
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def read(name):
    return json.loads((Path(__file__).parent / 'results' / (name+'.json')).read_bytes())


def check(actual, expected):
    if actual != expected:
        raise ValueError((actual, expected))


def timing():
    data = read('c58/link')
    for width in (40, 8):
        rows = [r for r in data if r['width'] == width]
        check(Counter(r['truth'] for r in rows), {'FREE': 8, 'BLOCK': 8})
        for arm in ('H_raw', 'H_all', 'H_pair', 'G_pair', 'G_all', 'X_pair', 'spread'):
            costs = width * sum(r['arms'][arm]['tick'] or 17 for r in rows)
            early = sorted(r['i'] for r in rows if r['truth']=='BLOCK' and r['arms'][arm]['timely'])
            false = [r['i'] for r in rows if r['truth']=='FREE' and r['arms'][arm]['tick']]
            print('C58', width, arm, costs, early, false)
            if width == 40 and arm in ('H_raw', 'H_all', 'H_pair', 'G_pair', 'G_all'):
                check((early, false), ([20, 23, 27, 35, 36], [25]))
            if arm == 'H_pair':
                check(len(early), 5)
        if width == 40:
            check(sum(r['arms']['H_pair']['changed'] for r in rows), 2)
            check([r['i'] for r in rows if r['arms']['H_pair']['timely']
                   and not r['swaps']['G_pair']['shared']], [])
            for r in rows:
                for k in ('H_raw','H_all'):
                    check(r['arms'][k]['opportunities'],r['arms']['H_pair']['opportunities'])
    rows = read('c59/four')
    check(Counter(r['truth'] for r in rows), dict(PENETRATION=567, FREE=227, CONTACT=118))
    for arm, counts in zip(('near','E','H','RGB','opposite_H'),
                           [(623,654),(607,654),(608,655),(607,654),(607,655)], strict=True):
        nums = []
        for mode in ('single','paired'):
            known = [(r['truth'],r['arms'][arm][mode]) for r in rows if r['arms'][arm][mode]!='UNKNOWN']
            for truth, decision in known:
                check(decision, 'REJECT' if truth=='PENETRATION' else 'PASS')
            nums.append(len(known))
        check(tuple(nums), counts)
        print('C59', arm, nums)


def shared():
    all_rows = read('c60/reuse')
    rows = [r for r in all_rows if any(r['trigger'])]
    for r in all_rows:
        check(any(r['trigger']),r['conflict'][2] and r['passed'][2])
    check(Counter((h,c) for r in all_rows for h,c,p in
                  zip(r['alert'], r['conflict'], r['passed'], strict=True) if p),
          {(True, True):42, (True, False):2, (False, True):42, (False, False):554})
    check([(r['key'],j,r['truth'][j],r['original'][j],r['receipts']['geo_H'][j])
           for r in rows for j in range(3) if r['alert'][j] and not r['conflict'][j]],
          [(k,1,'PENETRATION',192,192) for k in ('61/0','75/0')])
    check(sum(r['picks']['geo_H']==r['picks']['geo_RGB'] for r in rows),10)
    check(sum(len(r['tied']) < 9 for r in rows), 2)
    check(sorted(r['key'] for r in rows if any(hit and r['passed'][j] and not r['trigger'][j]
                 for j,hit in enumerate(r['receipts']['geo_H']))), ['34/1','55/1'])
    check((len(rows),sum(sum(r['trigger']) for r in rows)), (72,86))
    for name, want in [('geo_center',[24,24]), ('geo_H',[26,28]), ('geo_RGB',[26,28]),
                       ('geo_Z',[26,28]),('geo_shifted',[4,4]),('geo_opposite',[20,20])]:
        gain = [sum(1 for r in rows for j, hit in enumerate(r['receipts'][name])
                    if hit and r[mask][j]) for mask in ('trigger','passed')]
        check(gain,want)
        print('C60', name, gain)
    for panel,n,fn in [('c4',180,32),('c5',336,28)]:
        data = read('c61/'+panel)['rows']
        check(len(data),n)
        check(sum(p=='PASS' and y=='PENETRATION' for r in data
                  for p,y in zip(r['base'],r['truth'],strict=True)),fn)
        check(sum(k is not None for r in data for k in r['plans']['user_C17']),
              86 if panel=='c5' else 80)
        narrow = [r for r in data if r['plans']['wide_H'] and r['plans']['reuse_H']]
        check((len(narrow),sum(any(r['scans'][i]['hit'][j] for i in r['plans']['reuse_H'])
              for r in narrow for j,p in enumerate(r['base']) if p=='PASS')),
              (68,28) if panel=='c5' else (57,28))
        for r in data:
            for s in r['scans']:
                check(s['hit'],[s['start'] is not None and length>s['start'] for length in (.4,.6,.8)])
        for name in ('dedup','reuse_H','reuse_center','reuse_RGB'):
            count = hits = 0
            for r in data:
                ids = r['plans'][name]
                count += len(ids)
                for j,p in enumerate(r['base']):
                    if p=='PASS' and any(r['scans'][k]['hit'][j] for k in ids):
                        check(r['truth'][j], 'PENETRATION')
                        hits += 1
            expected = {'dedup':(79,26),'reuse_center':(72,24)}.get(name,(72,28))
            check((count,hits),expected if panel=='c5' else (69 if name=='dedup' else 64,32))
            print('C61',panel,name,count,hits)


def single():
    for panel in ('c4','c5'):
        rows = read('c62/'+panel+'_sparse')
        changes = read('c63/'+panel+'_change')
        for a,b in zip(rows,changes,strict=True):
            for name in ('i','history','side','j','truth','trigger','cols'):
                check(a[name],b[name])
            for k in ('H','RGB','shifted'):
                check([sum(pair) for pair in a['hits'][str(a['cols'][k])]],b['result'][k])
            if b['truth']!='PENETRATION':
                check(any(any(v) for v in b['result'].values()), False)
        for halves in (('H','center'),('center','H')):
            for i in range(16):
                hits = [r['truth'] for r in rows if any(r['hits'][str(r['cols'][k])][i][j]
                        for j,k in enumerate(halves))]
                check(hits, ['PENETRATION'] * (28 if panel=='c5' else 32))
        for k in ('C17','center','H','RGB'):
            hits = [sum(bool(sum(r['hits'][str(r['cols'][k])][i])) for r in rows if r['trigger'])
                    for i in range(16)]
            if k=='C17':
                check(hits, [16]+[26]*15 if panel=='c5' else [28]*12+[32]*4)
            else:
                check(hits, [32 if panel=='c4' else (24 if k=='center' else 26)]*16)
            print('C62',panel,k,min(hits),max(hits))
        for gate in ('base','any','H_cross','RGB_cross','H_changed','RGB_changed','full'):
            paid = [r for r in changes if r['trigger'] or r['ask'][gate]]
            for addr in ('H','RGB','G','shifted'):
                counts = [sum(bool(r['result']['H' if r['trigger'] else addr][i]) for r in paid)
                          for i in range(16)]
                if addr=='H' or gate=='RGB_changed':
                    print('C63',panel,gate,addr,len(paid),min(counts),max(counts))
                if gate=='RGB_changed':
                    check(len(paid),151 if panel=='c5' else 112)
                    check(counts, [32 if panel=='c4' else (28 if addr in ('H','RGB') else 26)]*16)


if __name__ == '__main__':
    timing()
    shared()
    single()
    archive = read('c63/jobs')
    for path, pin in archive['sha256'].items():
        check(hashlib.sha256((ROOT / path).read_bytes()).hexdigest(),pin)
    for run in archive['runs']:
        check(run['exit'],0)
    print('C58–C63 public receipt checks OK')

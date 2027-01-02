"""C64 post hoc. Isolate the gate from the location. Replays one PASS at a time."""
from itertools import product
from pathlib import Path
import hashlib
import json
import sys

DIR = Path(__file__).resolve().parents[2] / 'docs/goal/E4_69/results'
PINS = {
    'c64/c4_schedule':'33acb2a41dcbc28ec6257018d102abf0cf728d391315c4f17e698ad2b7aae790',
    'c64/c5_schedule':'a7a798852b1d483f7059fb2f931e3084e0addca7e2f00da858cea296f0ba49ae',
    'c62/c4_sparse':'54ba5f74375a39d50e43a88fb4422c798a96c32b9a32c0918364fb83fd728980',
    'c62/c5_sparse':'94234e76ff6e6f7094528f85d4f265069944d94e0a15135cdcc69bd1e2dc8d8d',
}
RISKS = ['off','H','E','RGB','opposite_H']
CHANGES = ['off','H','RGB','shifted']


def read(name):
    b = (DIR/(name+'.json')).read_bytes()
    if hashlib.sha256(b).hexdigest()!=PINS[name]:
        raise ValueError('unexpected schedule')
    return json.loads(b)


def plan(x, risk, conflict, cols):
    # All fields concern only this action. No outcome, batch priority or other action.
    original = conflict or risk['H']>=.5
    for old,r,c in product((0,1), RISKS, CHANGES):
        if (old and conflict) or (r!='off' and risk[r]>=.5) or (c!='off' and cols[c]!=4):
            yield f'{old}/{r}/{c}',x
    if original or cols['RGB']!=4:
        yield 'C63','H' if original else 'RGB'
    yield 'full',x


def schedule(book):
    keys = [f'{b}/{r}/{c}' for b,r,c in product((0,1),RISKS,CHANGES)]
    table = {name:{} for name in keys+['C63','full']}
    for i,row in enumerate(book['single']):
        b = book['batch'][row['i']]
        s,j = row['side'],row['j']
        risk = {m:a[s][j] for m,a in b['risk'].items()}
        for key,loc in plan('fixed',risk,b['conflict'][s][j],row['cols']):
            table[key][i] = loc
    return table


def run(panel):
    book = read('c64/'+panel+'_schedule')
    orders = schedule(book)
    measurements = read('c62/'+panel+'_sparse')
    for row,paid in zip(book['single'],measurements,strict=True):
        if any(paid[k]!=v for k,v in row.items()):
            raise ValueError('order mismatch')
    results = {}
    for arm,order in orders.items():
        results[arm] = dict(buy=sorted(order),proof={})
        for size,loc in product((32,64),('H','RGB','center','shifted')):
            if (arm=='C63' and loc!='H') or (size==64 and loc not in ('H','RGB')):
                continue
            key = f"{size}/"+('routed' if arm=='C63' else loc)
            proofs = {}
            for i,source in order.items():
                addr = book['single'][i]['cols'][loc if source=='fixed' else source]
                raw = measurements[i]['hits'][str(addr)]
                successes = [count>0 for pair in raw for count in
                             (pair if size==32 else [sum(pair)])]
                if any(successes):
                    if measurements[i]['truth']!='PENETRATION':
                        raise ValueError('unsafe refusal')
                    proofs[i] = ''.join('1' if hit else '0' for hit in successes)
            results[arm]['proof'][key] = proofs
    return results


if __name__=='__main__':
    with (Path(sys.argv[1])/'requests.json').open('x') as file:
        json.dump({k:run(k) for k in ('c4','c5')},file,separators=(',',':'))

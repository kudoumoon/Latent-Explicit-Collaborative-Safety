"""C39. Stress only previously purchased, timely pairs on sealed P1 streams."""
import json
from pathlib import Path
import sys

from .window import checked, require, write


def support(d,part):
    ends = set(d['timely'])
    first,second = set(d['primary']),set(d['added'])
    hits = {'joint':first|second, 'first':first, 'second':second}[part]
    ok = sorted(t for t in ends if {t-1,t}<=hits)
    require(part!='joint' or len(ok)==len(ends),'original witness')
    return ok


def stress(ends,width):
    require(width in (1,2) and ends==sorted(set(ends))
            and all(2<=t<=17 for t in ends),'ordered pairs')
    result = []
    for start in range(1,19-width):
        loss = set(range(start,start+width))
        result.append(next((t for t in ends if not loss.intersection((t-1,t))),None))
    require(all(result)==bool(ends and ends[-1]-ends[0]>=width+1),'span')
    return result


def evaluate(rows):
    result = {}
    for name in rows[0]['detail']:
        items = [r['detail'][name] for r in rows if r['label']=='BLOCK']
        modes = {}
        for part in ('first','second','joint'):
            ends = [support(item,part) for item in items]
            result_part = dict(n=len(ends),base=sum(bool(r) for r in ends),
                pairs=sum(map(len,ends)),spans=sorted(r[-1]-r[0] for r in ends if r))
            for width in (1,2):
                tests = [stress(r,width) for r in ends]
                per = [sum(v is not None for v in z) for z in zip(*tests,strict=True)]
                robust = sum(all(r) for r in tests)
                result_part[str(width)] = dict(robust=robust,worst=min(per),coverage=per,
                    lost=result_part['base']-robust,
                    earliest=[sorted(t for t in z if t is not None)
                              for z in zip(*tests,strict=True)])
            modes[part] = result_part
        modes['paid'] = sum(r['detail'][name]['paid'] for r in rows)
        result[name] = modes
    return result


def run(out,archive):
    src = json.loads(checked((archive/'e469bands1/ledger.json').read_bytes(),
        'e03a4dce2a950377d494e9706067c1817097b5b44cd40ee596615b87e7e9acb1'))
    old = json.loads(checked((archive/'e469strips1/ledger.json').read_bytes(),
        'f3716b39bc3d4e0c47da33acc36d8d636238fbf767497af776fff82373702d93'))
    require(set(src)==set('0123') and set(old)==set(src)|{'missing'},'folds')
    for f,group in src.items():
        for a,b in zip(group,old[f],strict=True):
            require(a['i']==b['i'] and a['label']==b['label']
                    and all(a['detail'][k]==v for k,v in b['detail'].items()),'C32 parity')
    src['missing'] = old['missing']
    events = {}
    for f,rows in src.items():
        require(len(rows)==(24 if f=='missing' else 16) and
                sum(r['label']=='BLOCK' for r in rows)*2==len(rows),'coverage')
        events[f] = [{'i':r['i'],'ends':{name:{part:support(d,part)
                      for part in ('first','second','joint')} for name,d in r['detail'].items()}}
                     for r in rows if r['label']=='BLOCK']
    write(out/'events.json',events)
    write(out/'summary.json',{f:evaluate(rows) for f,rows in src.items()})


if __name__=='__main__':
    run(*map(Path,sys.argv[1:]))

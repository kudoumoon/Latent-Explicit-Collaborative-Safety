"""D11. Factorial development replay of horizontal surface and visibility alignment."""
import csv
import hashlib
import json
import platform
from pathlib import Path
import sys
from datetime import datetime, timezone
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'experiments/E2_05_keep'))
from revisit import INTENTS, OPTIONS, sense, measures, evaluate, save, git
from wms.evidence import Scan

DEV=Path('outputs/E2_05_D08/run_20261215_150240_961612')
REF=Path('outputs/E2_05_D07/run_20261215_145723_805142/results.csv')


def scans_for(path):
    frames=dict(np.load(path))
    streams={k:[] for k in ['ORIGINAL','SURFACE','FREE','BOTH']}
    for t in range(25):
        frame={k:v[t] for k,v in frames.items()}
        k=frame['K'].copy()
        k[0,2]+=.5
        old=sense(frame,t)
        new=sense(dict(frame,K=k),t)
        for name in streams:
            surface=new if name in ('SURFACE','BOTH') else old
            free=new.free if name in ('FREE','BOTH') else old.free
            streams[name].append(Scan(free,surface.cells,surface.points,old.eye,t))
    return streams


def key(r):
    return tuple(str(r[k]) for k in ('episode','hint','angle','policy','t'))


def main():
    now=lambda:datetime.now(timezone.utc).isoformat()
    out=Path('outputs/E2_05_D11')/datetime.now(timezone.utc).strftime('run_%Y%m%d_%H%M%S_%f')
    raw=out/'raw'
    raw.mkdir(parents=True)
    print(out,flush=True)
    env=dict(start=now(),device='CPU',python=sys.version,numpy=np.__version__,
             platform=platform.platform(),commit=git('rev-parse','HEAD'),status=git('status','-sb'))
    assert __debug__ and json.loads((DEV/'input_manifest.json').read_text())['seeds']==[20501,20502,20503]
    paths=sorted((DEV/'raw').glob('*/frames.npz'))
    assert len(paths)==12
    save(out/'config.json',dict(dev=str(DEV),reference=str(REF),offset=.5,policies=OPTIONS,
                                timing=[15,24],intents=INTENTS))
    save(out/'input_manifest.json',{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths+[REF]})
    (out/'commands.txt').write_text('PYTHONPATH=src OPENBLAS_NUM_THREADS=1 python -B scripts/e205_alignment_replay.py\n')
    rows=[]
    for path in paths:
        episode=path.parent.name
        streams=scans_for(path)
        events={}
        for name,scans in streams.items():
            for intent in INTENTS:
                for policy in OPTIONS:
                    batch,steps=evaluate(scans,intent,policy,episode)
                    events[f'{name}-{intent[1]}-{policy}']=steps
                    rows.extend(dict(alignment=name,**r) for r in batch)
        save(raw/(episode+'.json'),events)
        print(episode,flush=True)
    old={key(r):r for r in csv.DictReader(REF.open())}
    assert len(old)==3744 and len(rows)==len({(key(r),r['alignment']) for r in rows})==14976
    by_key={}
    for r in rows:
        ref=old[key(r)]
        if r['alignment']=='ORIGINAL':
            for field in r.keys()-{'ns','alignment'}:
                assert ref[field]==('' if r[field] is None else str(r[field]))
        r.update(reference=float(ref['reference']),truth=ref['truth'],old=ref['decision'])
        by_key[key(r),r['alignment']]=r
    with (out/'results.csv').open('x') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    scores={}
    for name in streams:
        for p in OPTIONS:
            for t in [15,24]:
                sub=[r for r in rows if r['policy']==p and r['t']==t and r['alignment']==name]
                scores[f'{name}-{p}-{t}']=dict(**measures(sub),
                    new_leak=sum(r['truth']=='PENETRATION' and r['decision']=='PASS' and r['old']!='PASS' for r in sub),
                    prevented=sum(r['truth']=='PENETRATION' and r['decision']!='PASS' and r['old']=='PASS' for r in sub),
                    added_stops=sum(r['truth']!='PENETRATION' and r['decision']!='PASS' and r['old']=='PASS' for r in sub),
                    recovered=sum(r['truth']!='PENETRATION' and r['decision']=='PASS' and r['old']!='PASS' for r in sub),
                    rescan_new_leak=sum(t==24 and r['truth']=='PENETRATION' and r['decision']=='PASS'
                        and by_key[key(dict(r,t=15)),name]['decision']!='PASS' for r in sub))
    save(out/'metrics.json',scores)
    save(out/'checks.json',dict(complete=True,n_rows=len(rows),d07_matched=3744,order_invariant=True))
    save(out/'environment_report.json',dict(env,end=now()))


if __name__=='__main__':
    main()

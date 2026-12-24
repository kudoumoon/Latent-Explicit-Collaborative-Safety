"""Trusted-only selection and re-read. No raw dataset files go to Git."""
import json
import os
from pathlib import Path
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
sys.path.insert(0,os.environ['V7'])
from experiments.E4_66_admission.run import prepare, validate, digest, sha
from calibration import require, calibrate, path_cv


def collect(job):
    import v11_fetch
    idx, r, target = job
    x = validate(v11_fetch.fetch(r['trial']),depth=True,bank=False)
    for k,name in [('rgb','rgb'),('depth_m','depth'),('K_rgb','K')]:
        require(digest(x[k])==r[name],name)
    require(digest(x['camera_cv'],x['t_s'])==r['motion'] and
            digest(*(x[k] for k in sorted(x) if k not in {'rgb','depth_m','valid'}))==r['query'],
            'motion or command mismatch')
    n,h,w,_ = x['rgb'].shape
    k,affine,native = calibrate(x['K_rgb'],w,h)
    path_cv(x['camera_cv'],x['t_s'])
    path = target/f'{idx:03d}.npz'
    with path.open('xb') as fp:
        np.savez(fp,**{k:x[k] for k in ('rgb','camera_cv','t_s','K_rgb')})
    return dict(file=sha(path), shape=[n,h,w], K=x['K_rgb'].tolist(),
                native=native.tolist(), affine=affine.tolist(), model=k.tolist())


def main(out, old, diag):
    require(sha(old/'calls.jsonl')=='138b42dc41aa8f96ce264bc9ac49bca1f53edf9553e228fc0a0ffb633e1a9364'
            and sha(diag/'arrival.jsonl')=='7ffda1cda94a993a4454ed47c7142db390d26ebfd3abb6dd2fb841597ac3691c'
            and sha(old/'reader.json')=='4b989b9846f96b00f12a63c394337dbe0ad8af092d9eccf3b624639abdba8ca4',
            'source receipts')
    for p,v in json.loads((old/'reader.json').read_bytes()).items():
        require(sha(Path(os.environ['B'])/p)==v,'reader drift')
    allowed = [r['trial'] for r in prepare()]
    rows = [json.loads(l) for l in (old/'calls.jsonl').read_text().splitlines()]
    require(allowed==[r['trial'] for r in rows],'scope')
    extra = {r['trial']:r for r in map(json.loads,(diag/'arrival.jsonl').read_text().splitlines())}
    chosen = {}
    panel = []
    for r in rows:
        r = extra.get(r['trial'],r)
        if r['primary'] not in ('F1.1','F1.3','F1.4','F2.2','F2.3','F3.5','F5.1','F5.3'):
            continue
        key = (r['split'],r['primary'],r['source'],r['shape'][0],'depth_uv' in r['fields'])
        if chosen.setdefault(key,r['id']) == r['id']:
            panel.append(r)
    require(len(panel)==125 and len(chosen)==len(set(chosen.values()))==65,'panel')
    cases = {}
    for i,r in enumerate(panel):
        if r['split']=='train':
            cases.setdefault((r['shape'][0],r['K']),i)
    pilots = sorted(cases.values(), key=lambda i:panel[i]['shape'][0])
    order = pilots+[i for i in range(len(panel)) if i not in pilots]
    private = [{k:panel[i][k] for k in ('id','unit','trial','split','arm','primary','source')}
               for i in order]
    (out/'private.json').write_text(json.dumps(private))
    target = out/'numeric'
    target.mkdir()
    entries = []
    with ProcessPoolExecutor(3) as pool:
        for j,item in enumerate(pool.map(collect,[(j,panel[i],target) for j,i in enumerate(order)])):
            entries.append(item)
            if j==len(pilots)-1 or j==124:
                f = out/('pilot.json' if j<124 else 'panel.json')
                with f.open('x') as fp:
                    json.dump(dict(inputs=entries,pilots=len(pilots)),fp,allow_nan=False)
                print(f.name,sha(f),len(entries),flush=True)
            if j%10==0:
                print(j,item['shape'],item['K'][0][:3],flush=True)


if __name__=='__main__':
    main(*map(Path,sys.argv[1:4]))

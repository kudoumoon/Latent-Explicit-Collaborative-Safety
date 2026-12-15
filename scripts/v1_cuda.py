"""Numerical cross-check only. No device selection outside the caller's explicit mask."""
import csv, json, os, sys, time
from pathlib import Path
import numpy as np
import torch

def check(run):
    start=time.monotonic()
    assert os.environ['CUDA_VISIBLE_DEVICES'].startswith('GPU-') and torch.cuda.device_count()==1
    free,total=torch.cuda.mem_get_info()
    assert free>=1536*2**20
    torch.cuda.set_per_process_memory_fraction(128*2**20/total)
    cases=[]
    with (run/'results.csv').open() as f:
        for r in csv.DictReader(f):
            if (r['panel'],r['arm'],r['condition'])==('arms','base','clean'):
                cases.append(r)
    pts=np.full((len(cases),256,3),np.inf)
    paths=np.empty((len(cases),4,3))
    prev=None
    for i,r in enumerate(cases):
        key=run/'raw'/r['seed']/r['scene']
        if prev!=key:
            with np.load(str(key)+'_witness.npz') as d:
                points={t:d[t]['p'] for t in d}
            queries=json.loads(key.with_suffix('.json').read_text())['queries']
            prev=key
        p=points[r['tick']]
        pts[i,:len(p)]=p
        route=queries[r['tick']][r['cid']]
        paths[i]=route+[route[-1]]*(4-len(route))
    valid=np.isfinite(pts[:,:,0])
    pts[~valid]=0.
    p,a,mask=[torch.as_tensor(x,device='cuda') for x in (pts,paths,valid)]
    best=torch.full(mask.shape,torch.inf,device='cuda',dtype=torch.float64)
    dz=(abs(p[:,:,2]-a[:,0:1,2])-.30).clamp(min=0)
    for j in range(3):
        v=a[:,j+1:j+2,:2]-a[:,j:j+1,:2]
        offset=p[:,:,:2]-a[:,j:j+1,:2]
        frac=((offset*v).sum(-1)/v.square().sum(-1).clamp(min=1e-30)).clamp(0,1)
        best=torch.minimum(best,((offset-frac[:,:,None]*v).square().sum(-1)+dz.square()).sqrt())
    gaps=best.masked_fill(~mask,torch.inf).amin(1).cpu().numpy()-.20
    diffs=[]
    for g,r in zip(gaps,cases,strict=True):
        if not r['gap']:
            assert np.isinf(g) and not r['physical']
        else:
            assert r['physical']==('PENETRATION' if g<-.001 else 'CONTACT' if g<=.001 else 'FREE')
            diffs.append(float(abs(g-float(r['gap']))))
    assert max(diffs)<=1e-9 and len(cases)==952
    print(json.dumps(dict(device=torch.cuda.get_device_name(),torch=torch.__version__,queries=len(cases),
        points=int(valid.sum()),missing=len(cases)-len(diffs),state_changes=0,max_error_m=max(diffs),
        peak_allocated=torch.cuda.max_memory_allocated(),seconds=time.monotonic()-start)))
if __name__=='__main__':
    check(Path(sys.argv[1]))

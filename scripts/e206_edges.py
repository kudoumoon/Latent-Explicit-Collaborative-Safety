"""Post hoc attribution on raw measurements. Never a deployable unlimited memory."""
import csv
import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from e206_gpu import command, guard_gpu, now, LIMIT
import numpy as np
import torch

PIN = '4c218f466756bd165b6bf59c9db48750eeea90262494b9290f540039ff63c526'
ANGLES = np.arange(-30,31,5)
V = np.stack((np.cos(np.deg2rad(ANGLES)),np.sin(np.deg2rad(ANGLES))),axis=1)


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def layers(path):
    with np.load(path) as f:
        z = f['depth'][:,36]
        k = f['K']
        assert z.shape==(16,96) and np.all(k[:,0,2]==47.5)
        local = np.stack(((np.arange(96)-48)*z/k[:,0,:1],
                          (k[:,1,2:3]-36)*z/k[:,1,1:2],-z,np.ones_like(z)),axis=2)
        xy = (local@f['camera_to_world'].transpose(0,2,1))[:,:,:2]
        d2 = np.sum((xy-f['eye'][:,None,:2])**2,axis=-1)
        visible = (d2<=9) & f['valid'][:,36]
    raw = visible & (d2<=2.25**2)
    grid = np.zeros_like(visible)
    for t in range(16):
        indices = np.flatnonzero(visible[t])
        _,first = np.unique(np.rint(xy[t,indices]/.05),axis=0,return_index=True)
        grid[t,indices[first]] = True
    return xy.reshape(-1,2), np.stack([raw,grid & raw]).reshape(2,-1)


def compare(points, keep):
    start = time.monotonic()
    u = np.clip(points@V.T,0,1)
    dist = np.linalg.norm(points[:,:,None,:]-u[:,:,:,None]*V,axis=-1)-.25
    cpu = np.where(keep[:,:,:,None],dist[:,None],np.inf).min(axis=2)
    cpu_s = time.monotonic()-start
    start = time.monotonic()
    p,v,m = [torch.as_tensor(a,device='cuda') for a in (points,V,keep)]
    proj = (p[...,None,:]*v).sum(-1).clamp(0,1)
    delta = p[...,None,:]-proj[...,None]*v
    dist = delta.square().sum(-1).sqrt()-.25
    actual = dist[:,None].masked_fill(~m[...,None],float('inf')).amin(dim=2).cpu().numpy()
    gpu_s = time.monotonic()-start
    err = float(np.abs(cpu-actual).max())
    assert np.isfinite(cpu).all() and err<=1e-9
    for threshold in (-.001,.001):
        assert np.array_equal(cpu<threshold,actual<threshold)
        assert np.array_equal(cpu>threshold,actual>threshold)
    return cpu,dict(cpu_s=cpu_s, cuda_s=gpu_s, error=err)


def run(root,out,job):
    manifest = root/'snapshot_manifest.json'
    assert sha(manifest)==PIN
    files = json.loads(manifest.read_text())['files']
    assert sha(root/'results.csv')==files['results.csv']
    records = {}
    with (root/'results.csv').open() as f:
        for r in csv.DictReader(f):
            if r['policy']!='WIDE':
                continue
            key = r['episode'],int(r['angle'])
            records.setdefault(key,{})[r['hint']] = [r[k] for k in ('reference','truth','gap','decision','snapshot')]
    assert len(records)==3120 and all(r['-60']==r['60'] for r in records.values())
    names = sorted({e for e,a in records})
    assert len(names)==240
    guard_gpu(job,'gpu_start')
    torch.cuda.set_per_process_memory_fraction(LIMIT/torch.cuda.get_device_properties(0).total_memory)
    rows, batches = [], []
    for i in range(0,240,10):
        tensors = []
        for name in names[i:i+10]:
            path = root/'raw'/name/'frames.npz'
            assert sha(path)==files[str(path.relative_to(root))]
            tensors.append(layers(path))
        gaps,timing = compare(*(np.stack(x) for x in zip(*tensors)))
        batches.append(timing)
        for name,(raw,grid) in zip(names[i:i+10],gaps):
            for a,b,c in zip(ANGLES,raw,grid):
                ref,truth,final,decision,_ = records[name,a]['-60']
                final = float(final)
                assert b<=c+1e-9 and c<=final+1e-9
                stage = 'none'
                if truth=='PENETRATION' and decision=='PASS':
                    stage = 'raw' if b>=-.001 else 'grid' if c>=-.001 else 'later'
                rows.append(dict(episode=name,angle=a,reference=ref,truth=truth,raw=b,grid=c,
                                 final=final,decision=decision,loss=stage))
        print(i+10,now(),flush=True)
    guard_gpu(job,'gpu_end')
    job['reserved'] = torch.cuda.max_memory_reserved()
    job['allocated'] = torch.cuda.max_memory_allocated()
    assert job['reserved']<=LIMIT and len(rows)==3120
    with (out/'results.csv').open('x') as f:
        w = csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    summary = dict(source=PIN, commit=job['commit'],n=len(rows),batch_count=len(batches),
                   dangers=sum(r['truth']=='PENETRATION' for r in rows),
                   lost={s:sum(r['loss']==s for r in rows) for s in ['raw','grid','later']},
                   max_error_m=max(x['error'] for x in batches),
                   cuda_s=sum(x['cuda_s'] for x in batches),cpu_s=sum(x['cpu_s'] for x in batches),
                   peak_reserved=job['reserved'])
    (out/'metrics.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(summary)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('requires assertions')
    output = Path('outputs/E2_06_D03')/datetime.now(timezone.utc).strftime('run_%Y%m%d_%H%M%S_%f')
    output.mkdir(parents=True)
    print(output,flush=True)
    meta = dict(start=now(),pid=os.getpid(),env=dict(CUDA_VISIBLE_DEVICES=os.environ['CUDA_VISIBLE_DEVICES']),
                command=sys.argv,commit=command('git','rev-parse','HEAD'),torch=torch.__version__,
                numpy=np.__version__,python=sys.version,host=os.uname().nodename,status='interrupted')
    try:
        run(Path(sys.argv[1]),output,meta)
        meta['status']='completed'
    finally:
        meta['end']=now()
        (output/'job.json').write_text(json.dumps(meta,indent=2)+'\n')

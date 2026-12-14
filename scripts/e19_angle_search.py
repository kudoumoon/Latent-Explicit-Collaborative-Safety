"""Development falsification search. Enumerate directions using frozen dev maps only.
GPU and NumPy solve first intersection with disks at missing and occupied samples.
No labels enter the length proposals. Results are search traces, not incidence rates.
"""
import datetime
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

import numpy as np
import torch


def now():
    return datetime.datetime.now(datetime.timezone.utc)


def sample():
    return subprocess.check_output(['nvidia-smi','-i','0','--query-gpu=uuid,driver_version,memory.used,utilization.gpu',
                                    '--format=csv,noheader'], text=True).strip()


def first(points, directions, r2, device):
    if not len(points):
        return np.full(len(directions), np.inf)
    p = torch.as_tensor(points, device=device)
    blocks = []
    for d in torch.as_tensor(directions, device=device).split(256):
        along = d @ p.T
        across = d[:, :1]*p[:, 1]-d[:, 1:]*p[:, 0]
        radicand = r2 - across.square()
        delta = radicand.clamp_min(0).sqrt()
        stop = torch.where((radicand >= 0) & (along+delta >= 0), along-delta, torch.inf)
        blocks.append(stop.amin(dim=1).cpu().numpy())
    return np.concatenate(blocks)


root = Path('outputs/E1_9_cross_dev/run_20261214_191635_202539')
out = Path('outputs/E1_9_angles')/now().strftime('run_%Y%m%d_%H%M%S_%f')
out.mkdir(parents=True)
print(out, flush=True)
meta = dict(start=now().isoformat(), host=platform.node(), pid=os.getpid(),
            start_time=subprocess.check_output(['ps','-p',str(os.getpid()),'-o','lstart='],text=True).strip(),
            scheduler=None, logical=0, device=sample(), torch=torch.__version__, cuda=torch.version.cuda,
            numpy=np.__version__, cmd=sys.argv, commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
            budget_MiB=512, expected_s=15, status='started', experiment='E19-angle-development',
            run_id=out.name, root=str(root), tolerance=1e-8, max_length=1.25, checkpoint='one map per file',
            hashes={}, seconds={'cpu':0., 'cuda':0.}, max_difference=0.)
def save():
    (out/'job.json').write_text(json.dumps(meta,indent=2))
save()
start = time.monotonic()
a = np.linspace(0,np.pi/2,1801)
direction = np.stack([np.cos(a),np.sin(a)], axis=1)
axis = np.arange(-90,91)*.05
grid = np.stack(np.meshgrid(axis,axis,indexing='ij'),-1).reshape(-1,2)
support = np.flatnonzero((np.linalg.norm(grid,axis=1)<=1.501)&(grid.min(axis=1)>=-.251))
for seed in (401,402,403):
    for bits in ('00','01','10','11'):
        for policy in ('TWO','ALL'):
            key = f'{seed}_{bits}_{policy}'
            f = root/'raw'/f'{seed}_{bits}'/(policy+'.npz')
            meta['hashes'][key] = hashlib.sha256(f.read_bytes()).hexdigest()
            with np.load(f) as m:
                points = m['xy']
                missing = grid[np.setdiff1d(support, m['free'])]
            res = {}
            for device in ('cpu','cuda'):
                t = time.monotonic()
                limits = np.minimum(first(points,direction,.249**2,device),
                                    first(missing,direction,.25**2+1e-12,device))
                res[device] = np.maximum(0.,np.minimum(1.25,limits-1e-7))
                meta['seconds'][device] += time.monotonic()-t
            error = abs(res['cpu']-res['cuda'])
            meta['max_difference'] = max(meta['max_difference'], float(error.max()))
            np.savez(out/(key+'.npz'),direction=direction,**res)
            meta.update(heartbeat=now().isoformat(),last=key)
            save()
elapsed = time.monotonic()-start
meta.update(device_sample=sample(),peak_allocated=torch.cuda.max_memory_allocated(),
            elapsed_s=elapsed,device_hours=elapsed/3600,end=now().isoformat(),
            status='matched' if meta['max_difference']<=meta['tolerance'] else 'MISMATCH')
save()
print(meta['seconds'],meta['max_difference'],meta['status'])
assert meta['status']=='matched'

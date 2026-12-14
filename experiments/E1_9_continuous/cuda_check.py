"""Development only: CUDA float64 backprojection and distance oracle on logged sensors."""
import datetime
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

import numpy as np
import torch


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def smi():
    return subprocess.check_output(['nvidia-smi','-i','0',
        '--query-gpu=uuid,memory.used,utilization.gpu','--format=csv,noheader'],text=True).strip()


def check(path, device):
    raw = np.load(path/'frames.npz')
    depth, K, T, eye, valid = [torch.as_tensor(raw[k], device=device) for k in
                               ['depth','K','camera_to_world','eye','valid']]
    v,u = torch.meshgrid(torch.arange(72,device=device),torch.arange(96,device=device),indexing='ij')
    x = (u-K[:,0,2,None,None])*depth/K[:,0,0,None,None]
    y = (v-K[:,1,2,None,None])*depth/K[:,1,1,None,None]
    pixels = torch.stack((x,-y,-depth,torch.ones_like(x)),dim=-1)
    p = (pixels.flatten(1,2)@T.transpose(1,2))[:,:,:3]
    r = torch.linalg.vector_norm(p-eye[:,None],dim=-1)
    keep = valid.flatten(1) & (r<=3.)
    return p.cpu().numpy(),r.cpu().numpy(),keep.cpu().numpy()


if __name__=='__main__':
    source, out = map(Path,sys.argv[1:])
    out.mkdir(parents=True)
    meta = dict(start=now(),host=socket.gethostname(),pid=os.getpid(),
                process_start=subprocess.check_output(['ps','-o','lstart=','-p',str(os.getpid())],text=True).strip(),
                cmd=sys.argv, gpu=smi(),torch=torch.__version__,cuda=torch.version.cuda,
                mode='dev',status='started',expected_peak_MiB=256,checkpoint=None,
                scheduler=None,tol_m=1e-9,mask_mismatches_allowed=0,
                script_hash=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    def save():
        (out/'job.json').write_text(json.dumps(meta,indent=2))
    save()
    start = time.monotonic()
    torch.cuda.init()
    result = []
    for folder in sorted(source.glob('11_*')):
        a = time.monotonic()
        ref = check(folder,'cpu')
        b = time.monotonic()
        got = check(folder,'cuda')
        c = time.monotonic()
        # Compare all points and the spherical predicate, including rotated views.
        errors = [float(abs(x-y).max()) for x,y in zip(ref[:2],got[:2])]
        diffs = int((ref[2]!=got[2]).sum())
        result.append(dict(input=folder.name,sha256=hashlib.sha256((folder/'frames.npz').read_bytes()).hexdigest(),
                           cpu_s=b-a,cuda_s=c-b,xyz_radius_error=errors,mask_diff=diffs,
                           retained=int(ref[2].sum())))
        meta.update(results=result,heartbeat=now(),device_sample=smi())
        save()
        assert max(errors)<=1e-9 and diffs==0
    assert len(result)==2
    dt = time.monotonic()-start
    meta.update(end=now(),elapsed_s=dt,allocated_device_hours=dt/3600,
                max_allocated=torch.cuda.max_memory_allocated(),status='verified')
    save()
    print(json.dumps(meta,indent=2))

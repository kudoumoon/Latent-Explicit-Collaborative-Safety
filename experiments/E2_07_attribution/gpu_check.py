"""Compare archived point gaps in short FP64 batches, never influence the CPU diagnosis."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import numpy as np


def free():
    row = subprocess.check_output(['nvidia-smi','-i','1','--query-gpu=uuid,memory.free,utilization.gpu',
             '--format=csv,noheader,nounits'],text=True).strip().split(', ')
    if row[0]!=os.environ['CUDA_VISIBLE_DEVICES'] or int(row[1])<2048:
        raise RuntimeError('require only physical GPU 1 and 2 GiB headroom')
    return row


def main(folder):
    meta = dict(start=time.time(),pid=os.getpid(),before=free(),limit=128*2**20)
    import torch
    assert torch.cuda.device_count()==1
    torch.cuda.set_per_process_memory_fraction(meta['limit']/torch.cuda.get_device_properties(0).total_memory)
    data = folder/'raw.npz'
    with np.load(data) as f:
        points,segments,gaps = [f[k] for k in ('points','segment','gap')]
    assert all(a.dtype==np.float64 for a in (points,segments,gaps))
    errors = []
    before = time.monotonic()
    for i in range(0,len(gaps),65536):
        section = slice(i,i+65536)
        p,v = [torch.as_tensor(a[section,:2],device='cuda') for a in (points,segments)]
        scale = ((p*v).sum(1)/(v*v).sum(1)).clamp(0.,1.)
        got = (p-v*scale[:,None]).square().sum(1).sqrt().cpu().numpy()-.25
        ref = gaps[section]
        errors.append(float(abs(ref-got).max()))
        if errors[-1]>1e-9 or not np.array_equal((got<-.001),(ref<-.001)) or not np.array_equal(got>.001,ref>.001):
            raise RuntimeError(f'gap mismatch in batch starting at {i}')
    elapsed = time.monotonic()-before
    summary = dict(max_error=max(errors),batches=len(errors),rows=len(gaps),
                   threshold_mismatches=0,cuda_with_transfer_s=elapsed,
                   reserved_bytes=torch.cuda.max_memory_reserved(),torch=torch.__version__,
                   raw_sha256=hashlib.sha256(data.read_bytes()).hexdigest())
    assert summary['reserved_bytes']<=meta['limit']
    meta.update(end=time.time(),after=free(),**summary)
    for fn,d in [('gpu.json',summary),('gpu_job.json',meta)]:
        with (folder/fn).open('x') as f:
            json.dump(d,f,indent=2,allow_nan=False)
    print(summary)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('assertions required')
    main(Path(sys.argv[1]))

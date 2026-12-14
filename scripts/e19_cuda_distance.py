"""Dev only, cross-check all archived planar distances including threshold edges."""
from datetime import datetime,timezone
import os,sys,csv,json,hashlib,platform,subprocess,time
from pathlib import Path
import torch
import numpy as np

def now():
    return datetime.now(timezone.utc).isoformat()

def gpu():
    return subprocess.check_output(['nvidia-smi','-i','0','--query-gpu=uuid,driver_version,memory.used,utilization.gpu','--format=csv,noheader'],text=True).strip()

out=Path('outputs/E1_9_cuda')/datetime.now(timezone.utc).strftime('run_%Y%m%d_%H%M%S_%f')
out.mkdir(parents=True)
print(out,flush=True)
root=Path(sys.argv[1])
meta=dict(start=now(),pid=os.getpid(),start_time=subprocess.check_output(['ps','-p',str(os.getpid()),'-o','lstart='],text=True).strip(),scheduler=None,host=platform.node(),
          gpu=gpu(),logical=0,budget_MiB=512,expected_s=5,checkpoint='none, single batch',
          cmd=sys.argv,code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),torch=torch.__version__,cuda=torch.version.cuda,
          tolerance_m=1e-9,allowed_disagreements=0,status='started')
def save():
    (out/'job.json').write_text(json.dumps(meta,indent=2))
save()
t0=time.monotonic()
rows=list(csv.DictReader((root/'results.csv').open()))
files={}
clouds=[]
for r in rows:
    path=root/(r['seed']+'_'+r['blocked'])/(r['policy']+'.npz')
    if path not in files:
        files[path]=np.load(path)['xy']
    clouds.append(files[path])
xy=np.full((len(rows),max(map(len,clouds)),2),np.inf)
for i,p in enumerate(clouds):
    xy[i,:len(p)]=p
x0=time.monotonic()
pts=torch.tensor(xy,dtype=torch.float64,device='cuda')
length=torch.tensor([float(r['length']) for r in rows],device='cuda',dtype=torch.float64)[:,None]
x,y=pts.unbind(2)
dx=x-torch.minimum(torch.clamp(x,min=-.15),length-.15)
gap=torch.hypot(dx,y).amin(1)-.25
s=torch.where(gap<-.001,-1,torch.where(gap>.001,1,0))
got,states=gap.cpu().numpy(),s.cpu().numpy()
duration=time.monotonic()-x0
errors=[]
mismatch=[]
for i,r in enumerate(rows):
    if r['gap']=='':
        assert np.isposinf(got[i]) and r['observed']=='NO_SURFACE' and not len(clouds[i])
        continue
    errors.append(abs(got[i]-float(r['gap'])))
    if r['observed']!={-1:'PENETRATION',0:'CONTACT',1:'FREE'}[states[i]]:
        mismatch.append(i)
counts={}
for d in [-.001000001,-.001,-.000999999,.000999999,.001,.001000001]:
    z=torch.tensor(d,dtype=torch.float64,device='cuda')
    v=int(torch.where(z<-.001,-1,torch.where(z>.001,1,0)))
    assert v==(-1 if d<-.001 else 1 if d>.001 else 0)
    counts[str(d)]=v
dt=time.monotonic()-t0
meta.update(max_error_m=max(errors),contacts_checked=counts,disagreements=mismatch,
            n=len(rows),finite=len(errors),heartbeat=now(),end=now(),elapsed_s=dt,
            device_sample=gpu(),device_hours=dt/3600,cold_batch_s=duration,
            peak_allocated=torch.cuda.max_memory_allocated(),end_to_end_cpu_reference='different workload; no speed claim')
save()
assert np.isfinite(errors).all() and max(errors)<=1e-9 and not mismatch
meta['status']='verified'
save()
print(json.dumps(meta,indent=2))

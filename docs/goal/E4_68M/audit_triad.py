"""Post-hoc M78b: audit joint feasibility and hard inconsistencies from the sealed arrays."""
import json
from hashlib import sha256
from pathlib import Path
import sys
import numpy as np

base,out=map(Path,sys.argv[1:])
assert sha256((base/'coupling.npz').read_bytes()).hexdigest()=='6bff2b6bac6c9ce0a2e0b45ae8e1efca351342dfa2acab14d28c888ed4d603f3'
assert sha256((out/'triples.npz').read_bytes()).hexdigest()=='75c6ed9d88776c5cfee83a55cd6ba085b8d0593765376f5f2eb608091e70f3a5'
with np.load(base/'coupling.npz',allow_pickle=False) as prev,np.load(out/'triples.npz',allow_pickle=False) as z:
    i=z['edges']
    valid=prev['known'][i].all(1)
    assert valid.sum()==45699
    t=prev['pair_state'][i].swapaxes(1,2)
    y=(t==1)|(t==2)
    assert not ((y.sum(-1)%2)[valid]).any()
    result={}
    for name in z.files:
        if name=='edges':
            continue
        before=prev[name][i].swapaxes(1,2)
        after=z[name]
        def conflict(p):
            return ((p[...,1]+p[...,2]>=.5).sum(-1)%2).astype(bool)
        old,new=conflict(before),conflict(after)
        r=after-before
        assert abs(r[...,0]-r[...,3]).max()<1.e-11 and abs(r[...,1]-r[...,2]).max()<1.e-11
        assert abs(r[...,1]+r[...,0]).max()<1.e-11
        diff=((before[...,1]+before[...,2]-y)**2-(after[...,1]+after[...,2]-y)**2).sum(-1)
        assert diff[valid].min()>=-1.e-10
        result[name]=[int(old[valid].sum()),int(new[valid].sum()),int((~old&new&valid).sum()),
                      int((new&valid)[:,0].sum()),float(diff[valid].sum())]
        known=prev['known'][i].swapaxes(1,2)
        assert known[:,0].sum()==4025
        assert np.allclose(before[:,0],after[:,0],rtol=0,atol=1.e-12)
        gain=(before[...,1]+before[...,2]-y)**2-(after[...,1]+after[...,2]-y)**2
        result[name].extend([float(gain[m&known].sum()) for m in (t==0,y,t==3)])
        result[name].append(float(abs(before[:,0,:,1:3].sum(-1)-after[:,0,:,1:3].sum(-1)).max()))
    print(json.dumps(result,indent=2))

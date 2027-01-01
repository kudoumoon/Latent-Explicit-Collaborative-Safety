"""Independent M83 replay via probability products. CPU, sealed model outputs only."""
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
from scipy.special import expit


def main(job):
    blob = (job/'done.json').read_bytes()
    meta = json.loads(blob)
    file = job/'window.npz'
    assert sha256(file.read_bytes()).hexdigest()==meta['files']['window.npz']
    with np.load(file,allow_pickle=False) as data:
        z = {k:data[k] for k in data.files}
    y,f = z['active_block'],z['fixed_block']
    observed = z['observed']
    quiet = ~z['baseline'] & ~z['reference']
    assert (quiet&y).sum()==9 and np.array_equal(y,observed | z['later'])
    assert np.array_equal(z['later'],y & ~observed & f)
    ok = np.zeros_like(z['ok'])
    for i,j in zip(*np.where(y)):
        a,b = z['clock'][i,j]
        if z['later'][i,j]:
            b = 1.
        for t in range(24):
            ok[i,j,t] = a<=(t+1)/24 and (not t or b>t/24)
    assert np.array_equal(ok,z['ok'])
    prob,clock = {},{}
    for key,entry in meta['report'].items():
        hazard = expit(z['logits_'+key])
        alive = np.cumprod(1.-hazard,axis=2)
        mass = hazard.copy()
        mass[:,:,1:] *= alive[:,:,:-1]
        p = prob[key] = mass.sum(-1)
        assert np.max(abs(p+alive[:,:,-1]-1))<1.e-12
        assert abs(np.square(p-y).mean()-entry['brier'])<1.e-12
        time = clock[key] = (mass@((np.arange(24)+.5)/24))/p
        for name,mask in [('single',observed & ~f),('double',observed&f),
                          ('prior',observed),('wide',z['later']),('request',observed&(np.arange(34)==0))]:
            n,ce = entry[name]
            assert mask.sum()==n
            valid = (mass*ok).sum(2)[mask]/p[mask]
            assert abs(np.log(valid).sum()+ce)<1.e-7
        a,b,c = z['history'].T
        assert (p[a,c]>p[b,c]).sum()==entry['history'][0]
        h,j,k = z['pairs'].T
        assert (p[h,j]>p[h,k]).sum()==entry['action'][0]
        masks = [y&~f,y&f,~y&f,~z['y']&~z['contact'],z['contact']]
        for name,use in [('alarm',True),('original',np.arange(34)==0),
                         ('extra',~z['baseline']),('quiet',quiet)]:
            assert [int((use & (p>=.5) & m).sum()) for m in masks]==entry[name]
    def row(i,j,other):
        return [int(z['ids'][i]),int(j),int(z['component'][i]),bool(y[i,j]),bool(f[i,j]),
                bool(z['contact'][i,j]),bool(quiet[i,j]),float(prob[other][i,j]),
                float(prob['timed'][i,j]),float(clock['timed'][i,j])]
    result = dict(source=sha256(blob).hexdigest(),columns=['history','action','component','active',
                  'fixed','contact','quiet','control_p','timed_p','conditional_mean_s'])
    result['quiet'] = [row(i,j,'binary') for i,j in zip(*np.where(quiet & y))]
    changes = {}
    for key in ('binary','shuffle','geometry','coarse','roll','reverse','global'):
        rows = (prob['timed']>=.5)!=(prob[key]>=.5)
        changes[key] = [row(i,j,key) for i,j in zip(*np.where(rows))]
    result['changes'] = changes
    # Non-overlap is determined by the raw brackets, even within one discretized cell.
    l,r = z['clock'][...,0],z['clock'][...,1]
    i,a,b = np.where(observed[:,:,None] & observed[:,None,:] & (r[:,:,None]<l[:,None,:]))
    equal = abs(np.linalg.norm(z['action'][i,a],axis=1)-np.linalg.norm(z['action'][i,b],axis=1))<=1.e-6
    disjoint = ~(ok[i,a]&ok[i,b]).any(1)
    def summary(mask):
        return dict(total=int(mask.sum()),components=int(len(np.unique(z['component'][i[mask]]))),
                    wins={k:int(((value[i,a]<value[i,b]) & mask).sum()) for k,value in clock.items()})
    result['chronology'] = {k:summary(m) for k,m in [('separate_bins',disjoint),
                              ('same_or_overlap',~disjoint),('equal_length',equal),
                              ('equal_separate',equal&disjoint)]}
    result['requests'] = [row(i,0,'binary') for i in np.flatnonzero(y[:,0])]
    result['crossings'] = {k:[int(((v>=.5) & ~z['baseline'] & y).sum()),
                             int(((v>=.5) & ~z['baseline'] & ~z['y']).sum())] for k,v in prob.items()}
    print(json.dumps(result,indent=1))


if __name__=='__main__':
    main(Path(sys.argv[1]))

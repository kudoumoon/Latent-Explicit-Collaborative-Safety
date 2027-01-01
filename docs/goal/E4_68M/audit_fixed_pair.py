"""M78 raw audit. Check feasibility directly by solving for the all-three-positive mass."""
import sys
from pathlib import Path
from hashlib import sha256
import json

import numpy as np


def main(job,parent):
    meta=json.loads((job/'done.json').read_bytes())
    assert sha256((parent/'done.json').read_bytes()).hexdigest()==meta['parent']
    for d,fn in [(job,'coupling.npz'),(parent,'paired.npz')]:
        assert sha256((d/fn).read_bytes()).hexdigest()==json.loads((d/'done.json').read_bytes())['files'][fn]
    with np.load(job/'coupling.npz',allow_pickle=False) as z,np.load(parent/'paired.npz',allow_pickle=False) as ref:
        l,r,ok,t=[z[k] for k in ('first','second','known','pair_state')]
        for k in ('first','second','known','pair_state','history','site_index','fold','group'):
            assert np.array_equal(z[k],ref[k])
        refp=ref['independent']
        x=refp[...,1]+refp[...,3]
        y=refp[...,2]+refp[...,3]
        ids=z['history']
        site=z['site_index']
        look={(ids[a]//3,site[a],ids[a]%3,ids[b]%3):j for j,(a,b) in enumerate(zip(l,r))}
        a,b,c=np.array([[j,look[g,s,0,2],look[g,s,1,2]] for (g,s,u,v),j in look.items() if (u,v)==(0,1)]).T
        assert len(a)==1355
        use=ok[a]&ok[b]&ok[c]
        u,v,w=x[a],y[a],y[b]
        assert max(abs(u-x[b]).max(),abs(v-x[c]).max(),abs(w-y[c]).max())<1.e-10
        result={}
        for name,row in meta['report'].items():
            p=z[name]
            assert (p>=0.).all() and abs(p.sum(-1)-1.).max()<1.e-10
            err=max(abs(p[...,1]+p[...,3]-x).max(),abs(p[...,2]+p[...,3]-y).max())
            assert err<1.e-10
            i,j,k=p[a,:,3],p[b,:,3],p[c,:,3]
            low=np.maximum.reduce([np.zeros_like(i),i+j-u,i+k-v,j+k-w])
            high=np.minimum.reduce([i,j,k,1.-u-v-w+i+j+k])
            bad=(low-high>5.e-10)&use
            assert row['triangles'][:2]==[int(use.sum()),int(bad.sum())]
            assert abs(row['triangles'][2]-max(0.,2.*(low-high)[use].max()))<1.e-10
            d=p[...,1]+p[...,2]
            loss=(d-((t==1)|(t==2)))**2
            for g,n,_,ss,*_ in row['groups']:
                select=ok&(z['group'][:,None]==g)
                assert n==select.sum() and abs(loss[select].sum()-ss)<1.e-8
            result[name]=[float(err),int(bad.sum()),float(loss[ok].mean())]
        print(json.dumps(dict(scores=result,files=meta['files'],
                              constant=[float(z[f'constant_{f}'][0]) for f in range(4)])))


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))

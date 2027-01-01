"""M78b. Project three edge probabilities without looking at outcomes."""
import sys
from pathlib import Path
import numpy as np
from .event_witness import ig,check,save,digest,seal

PARENT='a913bcb0e42dc801f06fec287665a5f2ed33b3ee5abb236e3b77b6efb9cd2d38'
NORMAL=np.array([[1.,1.,1.],[1.,-1.,-1.],[-1.,1.,-1.],[-1.,-1.,1.]])
BOUND=np.array([2.,0.,0.,0.])


def project(p):
    """... x 3 x 4 tables in edge order AB, AC, BC and states NN,PN,NP,PP."""
    check(p.shape[-2:]==(3,4) and np.isfinite(p).all() and p.min()>=0. and
          np.max(abs(p.sum(-1)-1.))<1.e-10,'input')
    a,b=p[...,1]+p[...,3],p[...,2]+p[...,3]
    check(np.max(abs(a[...,0]-a[...,1]))<1.e-10 and
          np.max(abs(b[...,0]-a[...,2]))<1.e-10 and
          np.max(abs(b[...,1]-b[...,2]))<1.e-10,'shared marginals')
    d=p[...,1]+p[...,2]
    gap=d@NORMAL.T-BOUND
    check(((gap>1.e-10).sum(-1)<=1).all(),'unique face')
    m=gap.argmax(-1)
    g=np.maximum(0.,gap.max(-1))
    step=-g[...,None]*NORMAL[m]/3.
    fixed=p+step[...,None]*np.array([-.5,.5,.5,-.5])
    check(fixed.min()>=-1.e-12 and np.max(abs(fixed.sum(-1)-1.))<1.e-10,'simplex')
    check(np.max(abs(fixed[...,1]+fixed[...,3]-a))<1.e-10 and
          np.max(abs(fixed[...,2]+fixed[...,3]-b))<1.e-10,'preservation')
    i,j,k=np.moveaxis(fixed[...,3],-1,0)
    u,v,w=a[...,0],b[...,0],b[...,1]
    low=np.maximum.reduce([np.zeros_like(i),i+j-u,i+k-v,j+k-w])
    high=np.minimum.reduce([i,j,k,1.-u-v-w+i+j+k])
    check((low-high).max()<1.e-10,'triple')
    return fixed,d,step,g,m


def measure(pack,truth,known):
    _,d,step,g,m=pack
    y=(truth==1)|(truth==2)
    after=d+step
    complete=known.all(-1)
    delta=(d-y)**2-(after-y)**2
    slack=BOUND[m]-(NORMAL[m]*y).sum(-1)
    check((slack[complete]>=0.).all() and
          np.allclose(delta.sum(-1)[complete],((g*g+2.*g*slack)/3.)[complete],
                      atol=1.e-10,rtol=0.),'guarantee')
    def part(sel):
        use=sel[...,None]&known
        flips=[]
        for kind in (y,truth==0,truth==3):
            add=use&kind&(d<.5)&(after>=.5)
            drop=use&kind&(d>=.5)&(after<.5)
            flips.extend([int(add.sum()),int(drop.sum())])
        return [int(use.sum()),int((sel&(g>1.e-9)).sum()),float(((d-y)**2)[use].sum()),
                float(((after-y)**2)[use].sum()),*flips]
    return dict(complete=part(complete),partial=part(~complete),all=part(np.ones_like(complete)),
                original=part(complete & (np.arange(d.shape[1])==0)),
                bound=float((g[complete]**2).sum()/3.),max_gap=float(g.max()),
                minimum=float(pack[0].min()))


def main(out,parent):
    with ig.pp.artifact(out,parent,PARENT,'coupling.npz') as z:
        h,i,l,r=[z[k] for k in ('history','site_index','first','second')]
        lookup={(h[u]//3,i[u],h[u]%3,h[v]%3):j for j,(u,v) in enumerate(zip(l,r))}
        idx=np.array([[j,lookup[g,s,0,2],lookup[g,s,1,2]] for (g,s,u,v),j in lookup.items() if (u,v)==(0,1)])
        check(idx.shape==(1355,3) and len(np.unique(idx))==len(l)==4065,'triangle index')
        names=('independent','constant','endpoint','geometry','joint','rgbd','broadcast','shifted','pseudo')
        predictions={k:project(z[k][idx].swapaxes(1,2)) for k in names}
        sha=save(out,'triples.npz',edges=idx,**{k:v[0] for k,v in predictions.items()})
        t=z['pair_state'][idx].swapaxes(1,2)
        valid=z['known'][idx].swapaxes(1,2)
        check(valid.sum()==137468 and valid.all(-1).sum()==45699 and
              valid.all(-1)[:,0].sum()==1335,'coverage')
        report={k:measure(v,t,valid) for k,v in predictions.items()}
    seal(out,parent=PARENT,script=digest(Path(__file__)),files={'triples.npz':sha},report=report,
         scope='post-hoc, triplets of development histories only')


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))

"""M78. Estimate a local log cross-product ratio subject to frozen endpoint marginals."""
from pathlib import Path
import sys

import numpy as np
import torch
from scipy.optimize import minimize
from scipy.special import expit

from . import pair_consequence as pc
from .pair_consequence import w, transport_basis, check, edges

PARENT = '67ec9940145cb10413a68cdf5420ecd9c7bdd1a722fd48ba1669e29562194a61'
ARMS = ('constant','endpoint','geometry','joint','rgbd','broadcast','shifted','pseudo')


def couple(a,b,c):
    """Solve v(v+d)=exp(-2|c|)(u-v)(t-v), v is the smaller disfavoured cell."""
    lo,hi=np.minimum(a,b),np.maximum(a,b)
    upper=np.minimum(lo,1.-hi)
    d=hi-lo
    e=abs(1.-hi-lo)
    change=c>=0.
    gap=np.where(change,e,d)
    t=upper+np.where(change,d,e)
    rate=np.exp(-2.*abs(c))
    rhs=rate*upper*t
    linear=gap+rate*(upper+t)
    den=linear+np.sqrt(linear**2+4.*(1.-rate)*rhs)
    v=np.divide(2.*rhs,den,out=np.zeros_like(den),where=den>0.)
    other=upper-v
    mixed=np.where(change,other,v)
    stable=np.where(change,v,other)
    return np.stack([stable+np.maximum(1.-hi-lo,0.),mixed+np.maximum(a-b,0.),
                     mixed+np.maximum(b-a,0.),stable+np.maximum(hi+lo-1.,0.)],-1)


def slope(p):
    # Use the ratio to the minimum instead of inverting tiny probabilities.
    m=p.min(-1)
    den=np.divide(m[...,None],p,out=np.zeros_like(p),where=p>0.).sum(-1)
    return np.divide(4.*m,den,out=np.zeros_like(m),where=den>0.)


def objective(theta,x,a,b,y,known):
    p=couple(a,b,pc.potential(theta,x))
    err=(p[...,1]+p[...,2]-y)*known
    loss=(err**2).sum()/known.sum()
    grad=pc.gradient(2.*err*slope(p)/known.sum(),x)
    return loss+.0005*(theta@theta),grad+.001*theta


def fit(x,a,b,y,known):
    start=np.zeros(pc.width(x))
    sol=minimize(objective,start,args=(x,a,b,y,known),jac=True,method='L-BFGS-B',
                 options=dict(maxiter=600,maxcor=20,gtol=1.e-8,ftol=1.e-13))
    err=float(abs(sol.jac).max())
    check(sol.success and err<1.e-6 and np.isfinite(sol.x).all(),str((sol.message,err)))
    return sol.x,[int(sol.nit),err,float(sol.fun)]


def features(name,a,b,g,h,q,tr):
    parts=[np.ones((*a.shape,1))]
    stats=[]
    def add(v):
        mu=v[tr].mean((0,1))
        scale=np.sqrt(((v[tr]-mu)**2).sum(-1).mean())
        check(scale>0.,'scale')
        parts.append((v-mu)/scale)
        stats.extend([*mu,scale])
    if name!='constant':
        add(np.stack([a+b,abs(a-b),a*b],-1))
    if name not in ('constant','endpoint'):
        add(g)
    norm=np.sqrt((h[tr]**2).sum(-1).mean()) if h.shape[-1] else 1.
    check(norm>0.,'site variance')
    return (np.concatenate(parts,-1),h/norm,q),np.array([*stats,norm])


def consistency(d,l,r,known):
    # M77 edges are returned in site order within each group. Sort by
    # the underlying endpoint index and explicitly verify aligned triangles.
    order=np.lexsort((r,l))
    first=order[np.r_[True,l[order][1:]!=l[order][:-1]]]
    start=first[np.bincount(l,minlength=len(l))[l[first]]==2]
    table={(a,b):i for i,(a,b) in enumerate(zip(l,r))}
    nbr={int(l[t]):[] for t in start}
    for a,b in zip(l,r):
        if a in nbr:
            nbr[a].append(b)
    rows=np.array([[table[a,u],table[a,v],table[u,v]] for a,(u,v) in nbr.items()])
    check(len(rows)==1355 and len(np.unique(rows))==len(l),'triangles')
    x=d[rows]
    s=x.sum(1)
    gap=np.maximum(s-2.,2.*x.max(1)-s)
    ok=known[rows].all(1)
    return [int(ok.sum()),int((gap[ok]>1.e-9).sum()),float(max(0.,gap[ok].max()))]


def run(fitted,g,raw,rgbd,broadcast,shifted,q,alt,l,r,fold,t,valid,state):
    dist={k:np.full((*t.shape,4),np.nan) for k in ('independent',*ARMS)}
    fits={key:[] for key in ARMS}
    for f in range(4):
        tr=fold!=f
        train=tr[l]
        check(np.array_equal(train,tr[r]) and np.array_equal(q[l],q[r]),'split')
        end,scale=pc.standard(g,raw,q,tr,fitted[f'independent_scale_{f}'][0])
        prob=expit(pc.potential(fitted[f'independent_{f}'],end))
        a,b=prob[l],prob[r]
        dist['independent'][~train]=couple(a[~train],b[~train],np.zeros_like(a[~train]))
        for name in ARMS:
            h={'joint':raw,'pseudo':raw,'rgbd':rgbd,'broadcast':broadcast,'shifted':shifted}.get(name,raw[:,:0])
            x,stats=features(name,a,b,abs(g[l]-g[r]),abs(h[l]-h[r]),alt[l] if name=='pseudo' else q[l],train)
            theta,diag=fit(pc.restricted(x,train),a[train],b[train],
                           ((t==1)|(t==2))[train],valid[train])
            c=pc.potential(theta,pc.restricted(x,~train))
            dist[name][~train]=couple(a[~train],b[~train],c)
            state[f'{name}_{f}']=theta
            state[f'{name}_scale_{f}']=stats
            fits[name].append(diag)
            print(f,name,diag,flush=True)
    check(np.allclose(dist['independent'],fitted['independent'],atol=1.e-10,rtol=0.),'frozen distribution')
    return dist,fits


def main(out,data,core,cache,taps,site,parent):
    torch.set_num_threads(3)
    z,truth,_,query,fake,hidden,rgbd=w.inputs(out,data,core,cache,taps,site)
    ids,public=w.ir.public_inputs(data)
    public={k:v[:39] for k,v in public.items()}
    for key in ('z','pose','rgb'):
        end=public[key][:,48]
        check(np.array_equal(end,end[::3].repeat(3,0)),'endpoint')
    bank=transport_basis.build(dict(public,valid=public['z']>0.),torch.device('cpu'))
    h,i=np.where(truth[:,0]!=3)
    check(len(i)==4065 and np.array_equal((truth!=3),np.broadcast_to(truth[:,:1]!=3,truth.shape)),'grid')
    l,r=edges(h,i)
    group=z['family'][h[l]]
    fold=z['fold'][h]
    check(np.array_equal(group,z['family'][h[r]]) and
          all(len(set(fold[z['family'][h]==j]))==1 for j in np.unique(group)),'fold')
    y=truth[h,:,i]
    valid=(y[l]<2)&(y[r]<2)
    t=(y[l]==0).astype(int)+2*(y[r]==0)
    check(np.bincount(t[valid],minlength=4).tolist()==[130316,1678,3482,1992] and
          (~valid).sum()==742,'edges')
    q,alt=query[h,:,i],fake[h,:,i]
    availability=bank.available.numpy()[h,i]
    gap=bank.gap.numpy()[h,:,i].astype(float)
    mask=np.broadcast_to(availability[:,None,:],gap.shape)
    g=np.concatenate([np.where(mask,np.arcsinh(gap/.20),0.),mask],axis=-1)
    raw=hidden[h,i]
    broadcast=hidden.mean(1)[h]
    shifted=hidden[h,(i+780)%1560]
    del hidden
    fixed=z['fixed_block'][h[l]].astype(int)+z['fixed_block'][h[r]].astype(int)
    state=dict(history=h,site_index=i,first=l,second=r,pair_state=t,known=valid,fold=fold,
               group=group,fixed=fixed)
    with w.ig.pp.artifact(out,parent,PARENT,'paired.npz') as fitted:
        check(all(np.array_equal(v,fitted[k]) for k,v in state.items()),'aligned')
        dist,fits=run(fitted,g,raw,rgbd[h,i],broadcast,shifted,q,alt,l,r,fold,t,valid,state)
    base=dist['independent']
    report={}
    for name,p in dist.items():
        check(np.allclose(pc.factor(p),base,atol=1.e-10,rtol=0.) and
              np.allclose(p[...,1]-p[...,2],base[...,1]-base[...,2],atol=1.e-10,rtol=0.),
              'marginal or direction changed')
        report[name]=pc.scores(p,t,valid,l,r,group,fixed)
        d=p[...,1]+p[...,2]
        report[name]['triangles']=consistency(d,l,r,valid)
        old=base[...,1]+base[...,2]>=.5
        report[name]['changes']=[]
        for j in range(4):
            use=valid & (t==j)
            report[name]['changes'].append([int((use & ~old & (d>=.5)).sum()),
                                             int((use & old & (d<.5)).sum())])
    state.update(dist)
    check(all(np.isfinite(x).all() for x in state.values()),'complete')
    sha=w.save(out,'coupling.npz',**state)
    w.seal(out,files={'coupling.npz':sha},inputs=w.digest(data/'done.json'),core=w.PARENT,
           taps=w.bs.CACHE,site=w.ig.pp.SITE,cache=w.scale.CACHE,script=w.digest(Path(__file__)),
           fits=fits,known=int(valid.sum()),unknown=int((~valid).sum()),parent=PARENT,report=report,
           scope='F3 local paired relations. Both individual predictions frozen. No decision.')


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))

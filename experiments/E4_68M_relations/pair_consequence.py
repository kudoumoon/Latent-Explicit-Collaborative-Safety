"""M77. Paired consequences at common observed locations, conditional on site eligibility."""
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import minimize
from scipy.special import logsumexp

from . import event_witness as w, transport_basis
from .leverage import check, digest, seal


ARMS = ('independent','joint','geo_single','geometry','rgbd','broadcast','shifted','pseudo')


def law(l, r, c):
    return np.stack([np.zeros_like(l), l+c, r+c, l+r], -1)


def factor(p):
    a,b = p[...,1]+p[...,3], p[...,2]+p[...,3]
    return np.stack([(1.-a)*(1.-b),a*(1.-b),(1.-a)*b,a*b],-1)


def potential(theta, x):
    g,h,q = x
    return g@theta[:g.shape[-1]]+np.einsum('nac,nc->na',q,h@theta[g.shape[-1]:].reshape(h.shape[1],q.shape[2]))


def gradient(delta, x):
    g,h,q = x
    local = np.einsum('na,nac->nc',delta,q)
    return np.r_[np.einsum('na,nag->g',delta,g),(h.T@local).ravel()]


def width(x):
    return x[0].shape[-1]+x[1].shape[1]*x[2].shape[2]


def logits(theta, end, change, l, r):
    n = width(end)
    v = potential(theta[:n],end)
    c = potential(theta[n:],change) if change is not None else np.zeros_like(v[l])
    return v[l],v[r],c


def objective(theta,end,change,l,r,truth,known):
    n=width(end)
    z=law(*logits(theta,end,change,l,r))
    norm=logsumexp(z,axis=-1)
    target=np.take_along_axis(z,truth[...,None],-1)[...,0]
    mass=known.sum()
    loss=(norm-target)[known].sum()/mass
    d=np.exp(z-norm[...,None])
    d.reshape(-1,4)[np.arange(truth.size),truth.ravel()]-=1.
    d*=known[...,None]/mass
    delta=np.zeros(end[0].shape[:2])
    np.add.at(delta,l,d[...,1]+d[...,3])
    np.add.at(delta,r,d[...,2]+d[...,3])
    grad=gradient(delta,end)
    penalty=theta.copy()
    penalty[0]=0.
    if change is not None:
        penalty[n]=0.
        grad=np.r_[grad,gradient(d[...,1]+d[...,2],change)]
    return loss+.0005*(penalty@penalty),grad+.001*penalty


def fit(end,change,l,r,t,y):
    start=np.zeros(width(end)+(width(change) if change is not None else 0))
    result=minimize(objective,start,args=(end,change,l,r,t,y),jac=True,method='L-BFGS-B',
                    options=dict(maxiter=600,maxcor=20,gtol=1.e-8,ftol=1.e-13))
    e=float(abs(result.jac).max())
    check(result.success and e<1.e-6 and np.isfinite(result.x).all(),str((result.message,e)))
    return result.x,[int(result.nit),e,float(result.fun)]


def standard(g,h,q,tr,stats=None):
    if stats is None:
        center=g[tr].mean((0,1))
        a=np.sqrt(((g[tr]-center)**2).sum(-1).mean())
        b=np.sqrt((h[tr]**2).sum(-1).mean()) if h.shape[-1] else 1.
        stats=np.r_[center,a,b]
    check(np.isfinite(stats).all() and min(stats[-2:])>0.,'scale')
    x=np.concatenate([np.ones((*g.shape[:2],1)), (g-stats[:-2])/stats[-2]],-1)
    return (x,h/stats[-1],q),stats


def design(g,h,q,l,r,tr,stats=(None,None)):
    end,a=standard(g,h,q,tr,stats[0])
    delta,b=standard(abs(g[l]-g[r]),abs(h[l]-h[r]),q[l],tr[l],stats[1])
    check(np.array_equal(q[l],q[r]) and np.array_equal(tr[l],tr[r]),'same query and fold')
    return end,delta,(a,b)


def edges(history,site):
    rows=[]
    for base in range(0,39,3):
        for i,j in ((0,1),(0,2),(1,2)):
            l,r=[np.flatnonzero(history==base+a) for a in (i,j)]
            check(np.array_equal(site[l],site[r]) and len(l)>0,'paired locations')
            rows.append(np.stack([l,r]))
    return np.concatenate(rows,axis=1)


def restricted(x,sel):
    return tuple(q[sel] for q in x)


def predict(name,g,h,q,fold,l,r,t,known,extra,save):
    single=name in ('independent','geo_single')
    results=np.full((*t.shape,4),np.nan)
    diags=[]
    for f in range(4):
        tr=fold!=f
        paired=tr[l]
        ids=tr.cumsum()-1
        end,change,stats=design(g,h,q,l,r,tr)
        coef,diag=fit(restricted(end,tr),None if single else restricted(change,paired),
                      ids[l[paired]],ids[r[paired]],t[paired],known[paired])
        diags.append(diag)
        save[f'{name}_{f}']=coef
        save[f'{name}_scale_{f}']=np.stack(stats)
        print(f,name,diag,flush=True)
        def apply(x,y):
            left,right,c=logits(coef,x,None if single else restricted(y,~paired),l[~paired],r[~paired])
            z=law(left,right,c)
            return np.exp(z-logsumexp(z,axis=-1,keepdims=True))
        results[~paired]=apply(end,change)
        if name=='joint':
            for key in ('off','shuffle'):
                dst=save.setdefault(key,np.full_like(results,np.nan))
                if key=='off':
                    x,y=logits(coef,end,restricted(change,~paired),l[~paired],r[~paired])[:2]
                    z=law(x,y,0.)
                    dst[~paired]=np.exp(z-logsumexp(z,axis=-1,keepdims=True))
                else:
                    alt,rel,_=design(g,extra,q,l,r,tr,stats)
                    dst[~paired]=apply(alt,rel)
    save[name]=results
    return diags

def scores(p,t,valid,l,r,groups,fixed):
    check(np.isfinite(p).all() and (p>=0.).all() and np.allclose(p.sum(-1),1.),'probability')
    change=p[...,1]+p[...,2]
    flip=(t==1)|(t==2)
    y=np.eye(4)[t]
    loss=((p-y)**2).sum(-1)
    switch=(change-flip)**2
    marginal=((p[...,1]+p[...,3]-((t&1)>0))**2+(p[...,2]+p[...,3]-(t>1))**2)/2.
    d=(p[...,1]-p[...,2])*np.where(t==1,1.,-1.)
    def part(sel):
        v=valid & sel
        f=v & flip
        return [int(v.sum()),float(loss[v].sum()),float(switch[v].sum()),float(marginal[v].sum()),
                int(f.sum()),int((d[f]>1.e-12).sum()),int((abs(d[f])<=1.e-12).sum()),
                int(((change>=.5)&v).sum()),int(((change>=.5)&f).sum())]
    both=((t==1)&valid).any(-1)&((t==2)&valid).any(-1)
    opposite=[]
    for row in np.flatnonzero(both):
        pp=(t[row]==1)&valid[row]
        nn=(t[row]==2)&valid[row]
        opposite.append([int(row),int(groups[row]),int(pp.sum()),int(nn.sum()),
                         int((d[row,pp]>1.e-12).sum()),int((d[row,nn]>1.e-12).sum())])
    # The three comparisons at a given centre form a triangle. Each anchor
    # has two incident edges and compares two different alternative histories.
    anchors=[[] for _ in range(len(l))]
    for i,(a,b) in enumerate(zip(l,r)):
        anchors[a].append(i)
        anchors[b].append(i)
    check(all(len(x)==2 for x in anchors),'triangle')
    i,j=np.array(anchors).T
    eligible=valid[i]&valid[j]&(flip[i]!=flip[j])
    gap=(change[i]-change[j])*np.where(flip[i],1.,-1.)
    # Require the third edge to be known too.
    check(eligible.sum()==5100 and eligible[:,0].sum()==430,'triad coverage')
    triads=[]
    for group in np.unique(groups):
        v=eligible&(groups[i,None]==group)
        triads.append([int(group),int(v.sum()),int((gap[v]>1.e-12).sum()),
                       int((abs(gap[v])<=1.e-12).sum()),int(v[:,0].sum()),
                       int((gap[:,0][v[:,0]]>1.e-12).sum()),int((abs(gap[:,0][v[:,0]])<=1.e-12).sum())])
    return dict(all=part(True),original=part(np.arange(t.shape[1])==0),
                groups=[[int(u),*part(groups[:,None]==u)] for u in np.unique(groups)],
                classes=[part(t==j) for j in range(4)],fixed=[part(fixed==i) for i in range(3)],
                opposite=opposite,triads=triads)


def main(out,data,core,cache,taps,site):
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
    wrong=np.empty_like(raw)
    for u in range(39):
        idx=np.flatnonzero(h==u)
        wrong[idx]=raw[np.roll(idx,len(idx)//2)]
    del hidden
    state=dict(history=h,site_index=i,first=l,second=r,pair_state=t,known=valid,fold=fold,group=group)
    fits={}
    for name in ARMS:
        x={'geometry':raw[:,:0],'geo_single':raw[:,:0],'rgbd':rgbd[h,i],'shifted':shifted,
           'broadcast':broadcast}.get(name,raw)
        fits[name]=predict(name,g,x,alt if name=='pseudo' else q,fold,l,r,t,valid,wrong,state)
    state['product']=factor(state['joint'])
    fixed=z['fixed_block'][h[l]].astype(int)+z['fixed_block'][h[r]].astype(int)
    state['fixed']=fixed
    report={key:scores(state[key],t,valid,l,r,group,fixed) for key in (*ARMS,'off','shuffle','product')}
    j=transport_basis.PATHS.index('normal')
    have=mask[l,:,j]&mask[r,:,j]
    hard=(gap[l,:,j]<-.001).astype(int)+2*(gap[r,:,j]<-.001)
    hard_prob=np.eye(4)[hard]
    normal={}
    for name,p in [('normal',hard_prob),('joint',state['joint']),('geometry',state['geometry'])]:
        sel=valid&have
        flip=(t==1)|(t==2)
        normal[name]=[int(sel.sum()),int((sel&flip).sum()),
                      float(((p-np.eye(4)[t])**2).sum(-1)[sel].sum()),
                      float(((p[...,1]+p[...,2]-flip)**2)[sel].sum())]
    check(all(np.isfinite(x).all() for x in state.values()),'complete')
    sha=w.save(out,'paired.npz',**state)
    w.seal(out,files={'paired.npz':sha},inputs=w.digest(data/'done.json'),core=w.PARENT,
           taps=w.bs.CACHE,site=w.ig.pp.SITE,cache=w.scale.CACHE,script=w.digest(Path(__file__)),
           fits=fits,known=int(valid.sum()),unknown=int((~valid).sum()),normal=normal,
           availability=availability.sum(0).tolist(),report=report,
           scope='F3 conditional paired readout; no inference with an alternative history, no alarm.')


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))

"""Private verification of M77 site identity, outcomes and paired scores. No fitting."""
from hashlib import sha256
import json
from pathlib import Path
import sys
import numpy as np


def main(job,site):
    p=json.loads((job/'done.json').read_bytes())
    assert sha256((site/'done.json').read_bytes()).hexdigest()==p['site']
    for d,name in ((site,'sites.npz'),(job,'paired.npz')):
        meta=json.loads((d/'done.json').read_bytes())
        assert sha256((d/name).read_bytes()).hexdigest()==meta['files'][name]
    with np.load(job/'paired.npz',allow_pickle=False) as z,np.load(site/'sites.npz',allow_pickle=False) as s:
        h,i=z['history'],z['site_index']
        assert np.array_equal(np.stack([h,i]),np.array(np.where(s['masks_active'])))
        l,r=z['first'],z['second']
        assert np.array_equal(i[l],i[r]) and np.array_equal(h[l]//3,h[r]//3)
        assert (h[l]<h[r]).all() and len(set(zip(l,r)))==4065
        assert np.array_equal(z['fold'],s['fold'][h]) and np.array_equal(z['group'],s['component'][h[l]])
        assert np.array_equal(z['fold'][l],z['fold'][r])
        pos=s['upper_m'][h,:,i]<-.001
        known=pos|(s['lower_m'][h,:,i]>.001)
        valid=known[l]&known[r]
        assert np.array_equal(valid,z['known'])
        truth=pos[l].astype(int)+pos[r]*2
        assert np.array_equal(truth,z['pair_state'])
        p0=z['joint']
        x,y=p0[...,1]+p0[...,3],p0[...,2]+p0[...,3]
        assert np.allclose(z['product'],np.stack([1-x-y+x*y,x-x*y,y-x*y,x*y],axis=-1),rtol=0.,atol=1.e-13)
        a=p0[...,1]-p0[...,2]
        b=z['off'][...,1]-z['off'][...,2]
        assert not ((a*b<0.) & (abs(a)>1.e-12) & (abs(b)>1.e-12)).any()
        one=np.eye(4)[truth]
        report={}
        for name in p['report']:
            prob=z[name]
            err=(one-prob)
            loss=(err**2).sum(-1)
            sw=(err[...,1]+err[...,2])**2
            right=((truth==1)&(prob[...,1]-prob[...,2]>1.e-12))|((truth==2)&(prob[...,2]-prob[...,1]>1.e-12))
            for g,n,ls,ss,_,_,correct,*_ in p['report'][name]['groups']:
                sel=(z['group']==g)[:,None]&valid
                assert n==sel.sum() and abs(loss[sel].sum()-ls)<1.e-8
                assert abs(sw[sel].sum()-ss)<1.e-8 and (right&sel).sum()==correct
            report[name]=[int(valid.sum()),float(loss[valid].mean()),float(sw[valid].mean()),
                          int(right[valid].sum())]
        # Paired changes and counterexamples selected after the run only for illustration.
        # List the full frequency of each direction of transfer; choose first by stored order.
        flip=(truth==1)|(truth==2)
        q=p0[...,1]+p0[...,2]
        pred=q>=.5
        changes={}
        for key in ('independent','geometry','rgbd','product','off','shuffle','broadcast','pseudo'):
            alt=z[key]
            alt_flip=alt[...,1]+alt[...,2]
            other=alt_flip>=.5
            pairs=[]
            for condition in (valid,valid&(np.arange(34)==0)):
                for changed in (True,False):
                    for good in (True,False):
                        mask=condition&(pred!=other)&(flip==changed)&((pred==flip)==good)
                        loc=np.argwhere(mask)
                        example=[]
                        if len(loc):
                            j,a=map(int,loc[0])
                            example=[j,int(h[l[j]]),int(h[r[j]]),int(i[l[j]]),a,int(truth[j,a]),
                                     p0[j,a].tolist(),alt[j,a].tolist()]
                        pairs.append([int(mask.sum()),len(np.unique(z['group'][mask.any(-1)])),example])
            changes[key]=pairs
        print(json.dumps(dict(files=p['files'],scores=report,changes=changes)))


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))

"""M83. Query visible centres near each sweep segment, using no labels to assign sites."""
from pathlib import Path
import json
import sys

import numpy as np
import torch
from scipy.optimize import minimize

from . import azimuth as az, first_window as fw
from .azimuth import w, check, digest, pinned, seal
from .leverage import load, OWNER

ARMS = ('time','geometry','rgbd','broadcast','binary','shuffle','coarse','constant','timed')


def centres(z, k, action, use):
    """Nearest four valid terminal ray centres, ties resolved in image order."""
    _,sv,v = np.linalg.svd(action[use],full_matrices=True)
    check(sv[1]>1.e-6 and abs(action@v[-1]).max()<1.e-6,'motion plane')
    y,x = np.indices((30,52))
    uv = np.stack([x*12+6,y*12+6,np.ones_like(x)],-1).reshape(-1,3)
    rays = uv@np.linalg.inv(k.astype(float)).T@v.T
    line = action@v[:2].T
    norm = np.square(line).sum(1)[:,None]
    start = np.arange(fw.BINS)/fw.BINS
    feat = []
    index = None
    for slot in (48,36):
        depth = z[slot].astype(float).ravel()
        support = np.flatnonzero(depth>0.)
        check(len(support)>=4,'available rays')
        p = rays[support]*depth[support,None]
        inner = line@p[:,:2].T
        r2 = np.square(p[:,:2]).sum(-1)+np.maximum(0.,abs(p[:,2])-.30)**2
        progress = np.divide(inner,norm,out=np.zeros_like(inner),where=norm>0.)
        t = np.clip(progress[:,None,:],start[:,None],start[:,None]+1./fw.BINS)
        d = np.sqrt(np.maximum(0.,r2+t*(t*norm[:,None]-2.*inner[:,None])))
        idx = np.argsort(d,kind='stable',axis=-1)[...,:4]
        near = np.take_along_axis(d,idx,axis=2)
        feat.extend([.20/(.20+near[...,0]),.20/(.20+near.mean(2)),
                     (near<.199).mean(2),(near<=.201).mean(2)])
        if slot==48:
            index = support[idx]
    return index,np.stack(feat,-1)


def capture(out,data,core,cache,taps,cap,batches):
    check(pinned(out,cache)==w.scale.CACHE and pinned(out,taps)==w.bs.CACHE,'source')
    c = json.loads((cache/'done.json').read_bytes())
    pins = [digest(cap/'done.json'),*(pinned(out,d) for d in batches)]
    check(c['data']==digest(data/'done.json') and c['pins']==pins,'capture manifest')
    ids,full = w.ir.public_inputs(data)
    with w.ig.pp.artifact(out,core,w.PARENT,'physical.npz') as src:
        z = {k:src[k] for k in ('ids','component','fold','active_block','fixed_block','contact',
                                  'y','linked','baseline','reference')}
    check(np.array_equal(ids,z['ids']) and np.array_equal(ids[:39],np.arange(39)) and
          all(len(np.unique(z['fold'][z['component']==g]))==1 for g in np.unique(z['component'])),
          'asset split')
    z['action'] = full['action'][ids].astype(float)
    z['use'],_ = az.mf.exposure(z['action'],2)
    check((z['use'].sum(1)==33).all(),'33 train actions')
    z['end'] = np.array([az.digest_frame(full,h) for h in ids])
    meta = json.loads((taps/'done.json').read_bytes())
    check(tuple(w.ir.wb.TAPS)==(0,24,36,44,48) and tuple(w.ir.wb.LAYERS)==('B9','B21','H'),'slots')
    def read():
        for j in range(39):
            key = f'{j:03d}.pt'
            yield ids[j],w.field.core_taps.read(taps/key,meta['files'][key],meta['shape'][1:])
        for h,buf in w.ir.stream(ids[39:],(cap,*batches)):
            yield h,buf[0]
    arrays = {}
    count = 0
    for i,(h,buf) in enumerate(read()):
        check(ids[i]==h,'history order')
        depth = full['z'][h]
        address,g = centres(depth,full['k'][h],z['action'][i],z['use'][i])
        idx,pos = np.unique(address.ravel(),return_inverse=True)
        valid = np.flatnonzero(depth[48].ravel()>0.)
        roll = np.roll(valid,len(valid)//2)[np.searchsorted(valid,idx)]
        early = torch.nn.functional.layer_norm(
            buf[2].float().reshape(1560,3,2048),(2048,)).reshape(1560,-1).double().numpy()
        delta = w.s.hidden(buf)-early
        rgb = full['rgb'][h,[36,48]].astype(float).reshape(2,1560,3)/255.
        d = depth[[36,48]].reshape(2,1560,1).astype(float)
        sensor = np.concatenate([rgb,np.arcsinh(d/.20),d>0.],-1)
        row = dict(pixel=address[None],loc=(pos.reshape(address.shape)+count)[None],
                   geo=g[None],hidden=delta[idx],rgbd=(sensor[1]-sensor[0])[idx],
                   shifted=delta[roll],mean=delta[valid].mean(0,keepdims=True),
                   hist=np.full(len(idx),i),cell=idx)
        count += len(idx)
        for key,value in row.items():
            arrays.setdefault(key,[]).append(value)
        if i%20==0:
            print('surface',i,count,flush=True)
    bank = {k:np.concatenate(v) for k,v in arrays.items()}
    check(len(bank['geo'])==162 and np.array_equal(bank['pixel'],bank['cell'][bank['loc']]),
          'sparse gather')
    return z,bank,pins


def targets(out,owner,z):
    with load(out,owner,OWNER) as o:
        check(all(np.array_equal(o[k],z[k]) for k in
              ('ids','fold','component','active_block','fixed_block','contact','y')),'truth identity')
        z['clock'] = o['first_penetration_s']
        z['ok'],z['observed'],z['later'] = fw.windows(
            o['first_penetration'],z['clock'],z['active_block'],z['fixed_block'])
    for mask,expected in [(np.ones_like(z['use']),(231,22,5255)),(z['use'],(194,22,5130))]:
        check(tuple((mask & m).sum() for m in (z['observed'],z['later'],~z['active_block']))==expected,
              'active target counts')


def design(z,bank,tr):
    r = np.linalg.norm(z['action'],axis=-1)
    t = np.broadcast_to(fw.TIME,(*r.shape,fw.BINS))
    base = np.stack([t,t*t,np.maximum(t-.25,0.),np.maximum(t-.5,0.),
                     r[...,None]*t,z['action'][...,0,None]*t,z['action'][...,2,None]*t],-1)
    base = np.concatenate([np.ones((*t.shape,1)),base],-1)
    g = bank['geo']
    mean = g[tr].mean((0,1))
    scale = np.sqrt(np.square(g[tr]-mean).sum()/(tr.sum()*fw.BINS))
    check(scale>0. and np.isfinite(scale),'geometry')
    geo = np.concatenate([base,(g-mean)/scale],axis=-1)
    return base,geo,np.r_[mean,scale]


def standard(x,loc,tr):
    indices = np.unique(loc[tr])
    mean = x[indices].mean(0)
    scale = np.sqrt(np.square(x[indices]-mean).sum()/len(indices))
    check(scale>0. and np.isfinite(scale),'content')
    return (x-mean)/scale,np.r_[mean,scale]


def score_fold(z,bank,f,weights):
    val = z['fold']==f
    tr = z['use'] & ~val[:,None]
    local = bank['loc']
    time,g,weights[f'geo_{f}'] = design(z,bank,tr)
    t = np.column_stack([np.ones(fw.BINS),2.*fw.TIME-1.])
    ok = z['ok']
    alt,eligible,changed = fw.permute(ok,tr,z['observed'],z['fixed_block'])
    record = dict(fold=f,n=int(tr.sum()),observed=int((tr & z['observed']).sum()),
                  later=int((tr & z['later']).sum()),eligible=int(eligible.sum()),
                  changed=int(changed.sum()),groups=int(len(np.unique(z['component'][changed.any(1)]))),
                  fits={})
    # Supervision only. Coarsen observed activity into the original three intervals.
    cut = np.array_split(np.arange(fw.BINS),[6,12])
    coarse = np.concatenate([np.repeat(ok[...,c].any(-1,keepdims=True),len(c),axis=-1)
                             for c in cut],-1)
    coarse[z['later']] = ok[z['later']]
    native,stats = standard(bank['hidden'],local,tr)
    weights[f'native_{f}'] = stats
    scores = {}
    for key in ARMS:
        feature = time if key=='time' else g
        loc = local
        if key in ('time','geometry'):
            x = native[:,:0]
        elif key in ('rgbd','broadcast'):
            if key=='broadcast':
                loc = bank['hist'][local]
            x,weights[f'{key}_{f}'] = standard(bank['rgbd' if key=='rgbd' else 'mean'],loc,tr)
        else:
            x = native
        basis = t[:,:1] if key=='constant' else t
        target = {'binary':np.broadcast_to(z['active_block'][...,None],ok.shape),
                  'shuffle':alt,'coarse':coarse}.get(key,ok)
        init = np.zeros(feature.shape[-1]+x.shape[1]*basis.shape[1])
        init[0] = -6.
        result = minimize(fw.objective,init,args=(feature[tr],x,loc[tr],basis,target[tr]),
                          method='L-BFGS-B',jac=True,options=dict(maxiter=600,maxcor=20,
                                                               maxls=50,gtol=1.e-8,ftol=1.e-13))
        err = float(abs(result.jac).max())
        check(result.success and err<1.e-6,str((f,key,result.message,result.nit,err)))
        weights[f'{key}_{f}'] = result.x
        record['fits'][key] = [int(result.nit),err,float(result.fun)]
        scores[key] = fw.body(result.x,feature[val],x,loc[val],basis)
        if key=='timed':
            for name,u in [('roll',bank['shifted']),('global',bank['mean'][bank['hist']])]:
                scores[name] = fw.body(result.x,g[val],(u-stats[:-1])/stats[-1],loc[val],t)
            scores['reverse'] = fw.body(result.x,g[val],x,loc[val][:,:,::-1],t)
        print('fit',f,key,record['fits'][key],flush=True)
    return scores,record

def evaluate(z,s):
    logq,loss = fw.distribution(s)
    prob = -np.expm1(-loss)
    logp = np.log(prob)
    expected = (np.exp(logq-logp[...,None])*fw.TIME).sum(-1)
    nll = fw.likelihood(s.reshape(-1,fw.BINS),z['ok'].reshape(-1,fw.BINS))[0].reshape(prob.shape)
    conditional = nll+logp
    check(np.isfinite(logp).all() and (conditional[z['active_block']]>=-1.e-9).all(),'probabilities')
    obs = z['observed']
    earlier = z['clock'][:,:,None,1]<z['clock'][:,None,:,0]
    i,a,b = np.where(obs[:,:,None] & obs[:,None,:] & earlier)
    e = (prob-z['active_block'])**2
    h,u,v = z['pairs'].T
    j,k,m = z['history'].T
    def timing(mask):
        return [int(mask.sum()),float(conditional[mask].sum())]
    def subset(mask):
        return az.categories(z,mask & (prob>=.5))
    report = dict(brier=float(e.mean()),loss=float(nll.mean()),prior=timing(obs),
                  single=timing(obs & ~z['fixed_block']),double=timing(obs & z['fixed_block']),
                  request=timing(obs & (np.arange(34)==0)),wide=timing(z['later']),
                  earlier=az.rank(expected[i,b]-expected[i,a]),
                  action=az.rank(prob[h,u]-prob[h,v]),history=az.rank(prob[j,m]-prob[k,m]),
                  alarm=subset(True),original=subset(np.arange(34)==0),extra=subset(~z['baseline']),
                  quiet=subset(~z['baseline'] & ~z['reference']))
    comp = z['component']
    report['components'] = [[int(c),int((comp==c).sum()),float(e[comp==c].mean()),
                             *timing(obs & (comp==c)[:,None])] for c in np.unique(comp)]
    return report


def main(out,data,core,cache,taps,owner,cap,*batches):
    torch.set_num_threads(3)
    z,bank,pins = capture(out,data,core,cache,taps,cap,batches)
    targets(out,owner,z)
    scores,weights,fits = {},{},[]
    for fold in range(4):
        values,fit = score_fold(z,bank,fold,weights)
        fits.append(fit)
        for key,value in values.items():
            result = scores.setdefault(key,np.full(z['ok'].shape,np.nan))
            result[z['fold']==fold] = value
    check(all(np.isfinite(v).all() for v in scores.values()),'complete scores')
    check(digest(data/'private.json')==json.loads((data/'done.json').read_bytes())['private'],'groups')
    rows = json.loads((data/'private.json').read_bytes())['rows']
    z['group'] = np.unique([str(rows[i]['event']) for i in z['ids']],return_inverse=True)[1]
    z.update(az.comparisons(z))
    report = {k:evaluate(z,v) for k,v in scores.items()}
    sha = w.save(out,'window.npz',**z,**weights,pixel=bank['pixel'],
                 **{'logits_'+k:v for k,v in scores.items()})
    seal(out,files={'window.npz':sha},inputs=digest(data/'done.json'),core=w.PARENT,owner=OWNER,
         cache=w.scale.CACHE,taps=w.bs.CACHE,pins=pins,script=digest(Path(__file__)),
         formula=digest(Path(fw.__file__)),report=report,fits=fits,sites=len(bank['cell']),
         scope='Development only. Physical clock is a training or scoring target, never an input.')


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))

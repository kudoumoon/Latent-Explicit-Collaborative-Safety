"""M82. Train a single historical response field, then query its direction component."""
from pathlib import Path
import json
import sys

import numpy as np
from scipy.special import expit
import torch

from . import event_witness as w, motion_field as mf
from .direction_transfer import categories
from .leverage import pinned, digest, seal, check

ARMS = ('current','geometry','rgbd','mean','roll','late','delta','radial','joint')


def read(out,data,core,cache,taps,cap,batches):
    check(pinned(out,cache)==w.scale.CACHE and pinned(out,taps)==w.bs.CACHE,'caches')
    c = json.loads((cache/'done.json').read_bytes())
    pins = [digest(cap/'done.json'),*(pinned(out,d) for d in batches)]
    check(c['data']==digest(data/'done.json') and c['pins']==pins, 'source')
    ids, full = w.ir.public_inputs(data)
    p = {k:v[ids] for k,v in full.items()}
    del full
    with w.ig.pp.artifact(out,core,w.PARENT,'physical.npz') as src:
        z = {k:src[k] for k in ('ids','component','fold','active_block','fixed_block','contact',
                                  'y','linked','baseline','reference')}
    check(np.array_equal(z['ids'],ids) and np.array_equal(z['y'],z['active_block']|z['fixed_block'])
          and z['linked'].sum()==73 and z['linked'][:39].all(),'population')
    check(all(len(np.unique(z['fold'][z['component']==g]))==1 for g in np.unique(z['component']))
          and not np.intersect1d(z['component'][:39],z['component'][~z['linked']]).size,'asset split')
    def load(key):
        name = key+'.npy'
        check(digest(cache/name)==c['files'][name],name)
        return np.load(cache/name,allow_pickle=False,mmap_mode='r')
    valid = (p['z'][:,48]>0).reshape(len(ids),-1)
    for k,a in [('action',p['action']),('ids',ids),('valid',valid)]:
        check(np.array_equal(load(k),a),k)
    z['action'] = p['action'].astype(float)
    meta = json.loads((taps/'done.json').read_bytes())
    check(tuple(w.ir.wb.TAPS)==(0,24,36,44,48) and tuple(w.ir.wb.LAYERS)==('B9','B21','H'),'capture')
    def raw():
        for j in range(39):
            key = f'{j:03d}.pt'
            yield ids[j],w.field.core_taps.read(taps/key,meta['files'][key],meta['shape'][1:])
        for h,buf in w.ir.stream(ids[39:],(cap,*batches)):
            yield h,buf[0]
    rows = []
    for i,(h,buf) in enumerate(raw()):
        check(ids[i]==h and buf.shape[0]==5,'order')
        late = w.s.hidden(buf)
        early = torch.nn.functional.layer_norm(
            buf[2].float().reshape(1560,3,2048),(2048,)).reshape(1560,-1).double().numpy()
        def pool(x):
            return mf.moments(x,valid[i],w.ir.wb.GRID)
        a,b = pool(late)
        u,v = pool(late-early)
        rgb = p['rgb'][i,[36,48]].astype(float).reshape(2,1560,3)/255.
        depth = p['z'][i,[36,48]].astype(float).reshape(2,1560,1)
        sensor = np.concatenate([rgb,np.arcsinh(depth/.20),depth>0.],-1)
        color,_ = pool(np.hstack([sensor[1],sensor[1]-sensor[0]]))
        rows.append(dict(mean=np.stack([a[0],u[0]]),late=a,delta=u,roll=np.stack([b,v]),
                         joint=np.stack([a,u]),rgbd=color))
        if i%20==0:
            print('history',i,flush=True)
    check(len(rows)==162,'rows')
    x = {k:np.array([r[k] for r in rows]).reshape(len(rows),-1) for k in rows[0]}
    g = {k:load(k) for k in ('current','geometry')}
    # Verification of terminal observation equality is evaluation-only.
    z['end'] = np.array([digest_frame(p,h) for h in range(len(ids))])
    return z,x,g,pins


def digest_frame(p,h):
    from hashlib import sha256
    m = sha256()
    for k in ('rgb','z','pose'):
        m.update(p[k][h,48].tobytes())
    m.update(p['k'][h].tobytes())
    return m.hexdigest()


def design(g, psi, train):
    center = g[train].mean(0)
    scale = np.sqrt(np.square(g[train]-center).sum()/train.sum())
    check(np.isfinite(scale) and scale>0., 'geometry scale')
    return np.concatenate([psi,(g-center)/scale],-1),np.r_[center,scale]


def train(z,x,geom):
    n = len(z['ids'])
    d = z['action']
    results, weights, fits = {}, {}, []
    use0,_ = mf.exposure(d,2)
    basis = mf.plane_basis(d,use0)
    for held in range(3):
        use,test = mf.exposure(d,held)
        psi = mf.plane_basis(d,use)
        check(abs(psi-basis).max()<1.e-10,'projection invariance')
        normal = np.linalg.svd(d,full_matrices=False)[2][:,-1]
        reduced = np.linalg.svd(d*use[...,None],full_matrices=False)[2][:,-1]
        check(abs(1.-abs((normal*reduced).sum(-1))).max()<1.e-12, 'plane')
        z[f'test_{held}'] = test
        z[f'use_{held}'] = use
        scores = {k:np.full((n,34),np.nan) for k in (*ARMS,'dir','off')}
        for fold in range(4):
            val = z['fold']==fold
            tr = use & ~val[:,None]
            trh = tr.any(1)
            check(np.array_equal(~val,trh) and np.linalg.matrix_rank(psi[tr])==7,'rank')
            y = z['active_block']
            check(0<y[tr].sum()<tr.sum(),'class support')
            prefix = f'p{held}_{fold}_'
            features = {}
            for key in geom:
                features[key],weights[prefix+key+'_norm'] = design(geom[key],psi,tr)
            record = dict(held=held,fold=fold,histories=int(trh.sum()),count=int(tr.sum()),
                          positive=int(y[tr].sum()),contact=int(z['contact'][tr].sum()),
                          sigma_min=float(np.linalg.svd(psi[tr],compute_uv=False)[-1]),fits={})
            for key in ARMS:
                g = features['current' if key=='current' else 'geometry']
                if key in geom:
                    a = np.empty((n,0))
                else:
                    a,transform = mf.span(x['joint' if key=='radial' else key],trh)
                    weights[prefix+key+'_span'] = transform
                b = psi[...,:3] if key=='radial' else psi
                pred,directional,beta,diag = mf.learn(g,a,b,tr,y)
                scores[key][val] = pred[val]
                if key=='joint':
                    scores['dir'][val] = directional[val]
                    scores['off'][val] = (pred-directional)[val]
                weights[prefix+key] = beta
                record['fits'][key] = diag
            fits.append(record)
            print('fit',held,fold,record['count'],record['positive'],flush=True)
        check(all(np.isfinite(v).all() for v in scores.values()) and (scores['dir'][:,1]==0.).all(),
              'scoring')
        results[held] = scores
    return results,weights,fits

def comparisons(z):
    a = z['action']
    i,j,k,clean = w.ig.relative_events.pairs(z['group'],z['component'],z['fold'],z['linked'],a,
                                         dict(danger=z['y'],fixed=z['fixed_block']))
    i,j,k = i[clean],j[clean],k[clean]
    check(len(i)==349,'history denominator')
    equal = z['end'][i]==z['end'][j]
    h = np.stack([i,j,k],1)
    reverse = [(u,v,c,b) for u,v,c in h for t,r,b in h if t==v and r==u and u<v]
    check(len(reverse)==20,'reversal count')
    r = np.linalg.norm(a,axis=-1)
    same = (abs(r[:,:,None]-r[:,None,:])<=1.e-6)
    separate = np.linalg.norm(a[:,:,None]-a[:,None,:],axis=-1)>=.001
    ok = same & separate & (np.arange(34)[None,:]>=2) & (np.arange(34)[:,None]>=2)
    active = z['active_block'] & ~z['fixed_block']
    pairs = np.column_stack(np.where(ok & active[:,:,None] & ~z['y'][:,None,:]))
    return dict(history=h,exact=equal,reverse=np.array(reverse),pairs=pairs)


def rank(d):
    return [int((d>0.).sum()),int((d==0.).sum()),int(d.size)]


def evaluate(z, scores, held, mask):
    # Every contrast is formed within a single fitted model and fold.
    keep = mask[:,None] & z[f'test_{held}']
    check(keep.any(),'empty panel')
    h,a,b = z['pairs'].T
    valid = keep[h,a] & keep[h,b]
    h,a,b = h[valid],a[valid],b[valid]
    i,j,k = z['history'].T
    use = keep[i,k]
    exact = z['exact'][use]
    i,j,k = i[use],j[use],k[use]
    l,m,u,v = z['reverse'].T
    both = keep[l,u] & keep[l,v]
    one = keep[l,u] ^ keep[l,v]
    def four(s, index):
        gaps = np.array([s[l,u]-s[m,u],s[m,v]-s[l,v],s[l,u]-s[l,v],s[m,v]-s[m,u]])
        return [int((gaps[:,index]>0.).all(0).sum()),int(index.sum())]
    dr = scores['dir']
    def double(s):
        return s[l,u]-s[m,u]-s[l,v]+s[m,v]
    def counts(choice):
        return categories(z,keep & choice)
    base = z['baseline']
    panel = dict(total=counts(True),joint_miss=counts(~base & ~z['reference']),
                 components=int(len(np.unique(z['component'][mask]))),methods={})
    for key,s in scores.items():
        hist = s[i,k]-s[j,k]
        step = s[h,a]-s[h,b]
        entry = dict(history=rank(hist),same_end=rank(hist[exact]),action=rank(step),
                     difference=rank(double(s)[both]))
        if key!='dir':
            loss = (expit(s)-z['active_block'])**2
            entry.update(brier=float(loss[keep].mean()),both=four(s,both),one=four(s,one),
                         alarm=counts(s>=0.),original=counts((s>=0.) & (np.arange(34)==0)),
                         extra=counts((s>=0.) & ~base),quiet=counts((s>=0.) & ~base & ~z['reference']))
        panel['methods'][key] = entry
    joint = scores['joint']
    no = scores['off']
    # Pairwise exchange within history at fixed length, or across exact terminal sensor matches.
    d = joint[h,a]-joint[h,b]
    move = dr[h,a]-dr[h,b]
    old = joint[i,k]-joint[j,k]
    delta = dr[i,k]-dr[j,k]
    def changed(full, difference):
        swapped = full-2.*difference
        return dict(swap=rank(swapped),on_only=int(((full>0.) & (swapped<=0.)).sum()),
                    swap_only=int(((full<=0.) & (swapped>0.)).sum()))
    panel.update(motion_swap=changed(d,move),history_swap=changed(old[exact],delta[exact]),
                 added=counts((joint>=0.) & (no<0.)),lost=counts((joint<0.) & (no>=0.)))
    return panel


def main(out,data,core,cache,taps,cap,*batches):
    torch.set_num_threads(3)
    z,x,g,pins = read(out,data,core,cache,taps,cap,batches)
    scores,weights,fits = train(z,x,g)
    check(digest(data/'private.json')==json.loads((data/'done.json').read_bytes())['private'],
          'event identity')
    rows = json.loads((data/'private.json').read_bytes())['rows']
    z['group'] = np.unique([str(rows[i]['event']) for i in z['ids']],return_inverse=True)[1]
    z.update(comparisons(z))
    panels = dict(all=np.ones(len(z['ids']),bool),f3=np.arange(len(z['ids']))<39,
                  extra=z['linked'] & (np.arange(len(z['ids']))>=39),outside=~z['linked'])
    check(not (z['test_0'] & z['test_1']).any() and
          np.all((z['test_0'] | z['test_1'])==(np.arange(34)!=1)),'sector split')
    report = {}
    for held,arms in scores.items():
        report[str(held)] = {k:evaluate(z,arms,held,mask) for k,mask in panels.items()}
        z.update({f's{held}_'+k:v for k,v in arms.items()})
    sha = w.save(out,'azimuth.npz',**z,**weights)
    seal(out,files={'azimuth.npz':sha},inputs=digest(data/'done.json'),core=w.PARENT,
         cache=w.scale.CACHE,taps=w.bs.CACHE,pins=pins,script=digest(Path(__file__)),
         formula=digest(Path(mf.__file__)),report=report,fits=fits,
         scope='Development only. No independent evaluation, proposed actions only, no physical decisions.')


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))

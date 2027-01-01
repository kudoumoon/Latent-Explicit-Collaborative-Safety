"""M82b. Sensitivity of M82 to the mass of each training history."""
import json
from pathlib import Path
import sys
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from . import azimuth as az
from .azimuth import check, digest, mf, w

PARENT = '0b7ed59c3c986e27fb12a845a87eff351885d458f02b3e4ff053f33a78caee9d'


def weights(train):
    n = train.sum(1)
    rows = np.flatnonzero(n)
    check(len(rows)>0,'empty training')
    return 1./n[np.where(train)[0]]/len(rows)


def loss(beta, design, encoding, basis, train, y):
    h,a = np.where(train)
    mass = weights(train)
    g = design[h,a]
    k = g.shape[1]
    mat = beta[k:].reshape(encoding.shape[1],basis.shape[-1])
    field = encoding@mat
    u = basis[h,a]
    scores = g@beta[:k]+(field[h]*u).sum(1)
    err = mass*(expit(scores)-y[h,a])
    slope = np.zeros_like(field)
    np.add.at(slope,h,err[:,None]*u)
    jac = np.r_[g.T@err,(encoding.T@slope).ravel()]
    jac[1:] += .001*beta[1:]
    value = mass@(np.logaddexp(0.,scores)-scores*y[h,a])
    return value+.0005*np.square(beta[1:]).sum(),jac


def refit(z,x,geom,old):
    results,params,fits = {},{},[]
    for held in range(3):
        use,test = mf.exposure(z['action'],held)
        psi = mf.plane_basis(z['action'],use)
        for field,v in [('use',use),('test',test)]:
            k = f'{field}_{held}'
            check(np.array_equal(v,old[k]),k)
            z[k] = v
        scores = {name:np.full(use.shape,np.nan) for name in (*az.ARMS,'dir','off')}
        for f in range(4):
            val = z['fold']==f
            tr = use & ~val[:,None]
            mass = weights(tr)
            check(np.allclose(np.bincount(np.where(tr)[0],weights=mass,minlength=len(val)),
                              (~val)/(~val).sum(),rtol=0.,atol=1.e-14),'history weight')
            count = tr[~val].sum(1)
            group = dict(held=held,fold=f,count=int(tr.sum()),positive=int(z['active_block'][tr].sum()),
                         range=[int(count.min()),int(count.max())],
                         distribution=np.bincount(count).tolist(),
                         rate=float(mass@z['active_block'][tr]),fits={})
            for name in az.ARMS:
                key = 'current' if name=='current' else 'geometry'
                g,stats = az.design(geom[key],psi,tr)
                pref = f'p{held}_{f}_'
                check(np.array_equal(stats,old[pref+key+'_norm']),'normalization')
                enc = np.empty((len(val),0))
                if name not in geom:
                    u = x['joint' if name=='radial' else name]
                    a = u-u[~val].mean(0)
                    a /= np.sqrt(np.square(a[~val]).sum()/(~val).sum())
                    gram = a@a[~val].T
                    enc = gram@old[pref+name+'_span']
                    check(abs(enc@enc[~val].T-gram).max()<1.e-8,'span')
                b = psi[...,:3] if name=='radial' else psi
                init = np.zeros(g.shape[-1]+enc.shape[1]*b.shape[-1])
                opt = minimize(loss,init,args=(g,enc,b,tr,z['active_block']),jac=True,
                               method='L-BFGS-B',options=dict(maxiter=600,maxcor=20,
                                                             gtol=1.e-8,ftol=1.e-13))
                err = float(abs(opt.jac).max())
                check(opt.success and err<1.e-6,str((opt.message,err)))
                params[pref+name] = opt.x
                group['fits'][name] = [int(opt.nit),err,float(opt.fun)]
                j = g.shape[-1]
                terms = (enc@opt.x[j:].reshape(enc.shape[-1],b.shape[-1]))[:,None]*b
                pred = g@opt.x[:j]+terms.sum(-1)
                scores[name][val] = pred[val]
                if name=='joint':
                    direction = terms[...,3:].sum(-1)
                    scores['dir'][val] = direction[val]
                    scores['off'][val] = (pred-direction)[val]
            print('weighted',held,f,group['range'],flush=True)
            fits.append(group)
        check(all(np.isfinite(s).all() for s in scores.values()),'prediction coverage')
        results[held] = scores
    return results,params,fits


def main(out,data,core,cache,taps,prev,cap,*batches):
    az.torch.set_num_threads(3)
    z,x,g,pins = az.read(out,data,core,cache,taps,cap,batches)
    with w.ig.pp.artifact(out,prev,PARENT,'azimuth.npz') as old:
        check(all(np.array_equal(v,old[k]) for k,v in z.items()),'parent identity')
        scores,params,fits = refit(z,x,g,old)
        z['group'] = old['group']
        z.update(az.comparisons(z))
        delta = {key:float(abs(v-old['s2_'+key]).max()) for key,v in scores[2].items()}
        check(max(delta.values())<1.e-4 and
              all(np.array_equal(v>=0.,old['s2_'+k]>=0.) for k,v in scores[2].items() if k!='dir'),
              'equal-count control '+str(delta))
    report = {}
    for held,arms in scores.items():
        report[str(held)] = az.evaluate(z,arms,held,np.ones(len(z['ids']),bool))
        z.update({f's{held}_'+k:v for k,v in arms.items()})
    sha = w.save(out,'weighted.npz',**z,**params)
    az.seal(out,files={'weighted.npz':sha},inputs=digest(data/'done.json'),core=w.PARENT,
            cache=w.scale.CACHE,taps=w.bs.CACHE,pins=pins,script=digest(Path(__file__)),
            parent=PARENT,report=report,fits=fits,delta=delta)


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))

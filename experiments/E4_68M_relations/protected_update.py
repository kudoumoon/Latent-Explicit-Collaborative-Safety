"""M87. Conditional corrections to the frozen M23 point-risk readout."""
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import minimize, nnls
from scipy.special import expit, logit

from . import event_moment as em, source_game as sg
from .leverage import check, load, digest, pinned, seal
from .signature_targets import save

PARENT = '7812a1aaadfdbf7b06f59de4d7b33c85756ed336e993d7ba85647609308376ca'
FEATURES = ('geometry','motion','mass','full','roll','global_mean','shifted')
MODES = ('replace','offset','constrained')


def inputs(out, model, parent, integral):
    with (load(out, model, sg.last.lev.fs.PINS['model']) as m,
          em.ig.pp.artifact(out,parent,PARENT,'predictions.npz') as p,
          em.ig.pp.artifact(out,integral,em.PIN,'predictions.npz') as v):
        keys = ('ids','component','fold','y','contact','active_block','fixed_block')
        check(all(np.array_equal(p[k],v[k]) for k in keys), 'split and targets')
        ix = np.searchsorted(m['ids'],p['ids'])
        check(np.array_equal(m['ids'][ix],p['ids']) and not v['linked'].any()
              and len(ix)==89 and np.array_equal(m['hy'][ix],p['m23_hy']), 'model order')
        gate = p['gate']
        h,a = np.nonzero(gate)
        check(gate.shape==(89,34) and gate.sum()==100 and not p['protect'][gate].any(),
              'scope')
        z = {k:(p[k][h] if p[k].ndim==1 else p[k][gate]) for k in keys}
        z['action'] = a
        prob = m['hy_risk'][ix][gate].astype(float)
        check(np.isfinite(prob).all() and ((prob>0.) & (prob<1.)).all()
              and np.array_equal(prob>=.5,p['m23_hy'][gate]), 'risk')
        b = logit(prob)
        x = {k:v['design_'+k][gate].astype(float) for k in FEATURES}
        x.update(constant=b[:,None][:,:0],calibrate=b[:,None],
                 overlap=p['design_joint'][gate],marginal=p['design_joint_base'][gate])
        x['redundant'] = np.column_stack((x['marginal'],(p['joint_cap']-p['joint_expected'])[gate]))
        check(all(t.ndim==2 and np.isfinite(t).all() for t in x.values()) and
              np.array_equal(x['overlap'][:,:-1], x['marginal']), 'inputs')
    return z,b,x


def fit(x,b,y,mode):
    check(mode in MODES and b.shape==y.shape==(len(x),) and
          set(np.unique(y))=={False,True}, 'train spec')
    center,sd = x.mean(0),x.std(0)
    valid = sd>1.e-10
    t = np.column_stack([np.ones(len(x)),(x[:,valid]-center[valid])/sd[valid]])
    offset = np.zeros_like(b) if mode=='replace' else b
    keep = (b>=0) & y
    check(keep.any(), 'positive exposure')
    A,lower = t[keep],-.5*b[keep]

    def obj(w):
        l = offset+t@w
        penalty = w*.001
        penalty[0] = 0.
        return (np.mean(np.logaddexp(0.,l)-y*l)+.5*w@penalty,
                t.T@(expit(l)-y)/len(t)+penalty)

    constrained = mode=='constrained'
    cons = [{'type':'ineq','fun':lambda w:A@w-lower,'jac':lambda _:A}] if constrained else []
    initial = np.zeros(t.shape[1])
    opt = minimize(obj,initial,method='SLSQP',jac=True,constraints=cons,
                   options=dict(maxiter=1500,ftol=1.e-13))
    value,grad = obj(opt.x)
    slack = A@opt.x-lower
    active = (slack<=1.e-6) & constrained
    mult = np.zeros(len(slack))
    if active.any():
        mult[active] = nnls(A[active].T,grad)[0]
    station = float(np.max(abs(grad-A.T@mult)))
    comp = float(np.max(abs(slack*mult)))
    start = obj(initial)[0]
    check(opt.success and np.isfinite(opt.x).all() and value<=start+1.e-8
          and station<1.e-5 and comp<1.e-5 and (not constrained or min(slack)>=-1.e-7),
          str((opt.message,station,comp,min(slack),value,start)))
    slope = np.zeros_like(center)
    slope[valid] = opt.x[1:]/sd[valid]
    coef = np.r_[opt.x[0]-center@slope,slope]
    check(abs((coef[0]+x@coef[1:])-t@opt.x).max()<1.e-8, 'unscale')
    after = b[keep]+A@opt.x if mode!='replace' else A@opt.x
    stats = dict(kept=int(keep.sum()),binding=int(active.sum()),lost=int((after<0).sum()),
                 obj=float(value),start=float(start),station=station,comp=comp,
                 slack=float(slack.min()) if constrained else None,nit=int(opt.nit))
    return coef, stats


def learn(z,b,x):
    y,g,f = z['y'],z['component'],z['fold']
    score = dict(original=b)
    params,logs = {},{}
    for mode in MODES:
        for name,t in x.items():
            key = mode+'_'+name
            score[key] = np.full_like(b,np.nan)
            if name=='full':
                score[mode+'_exchange'] = np.full_like(b,np.nan)
            for fold in range(4):
                val = f==fold
                tr = ~val
                check(val.any() and not np.intersect1d(g[tr],g[val]).size, 'asset split')
                coef,stats = fit(t[tr],b[tr],y[tr],mode)
                params.setdefault(key,[]).append(coef)
                logs.setdefault(key,[]).append(stats)
                bias = coef[0]+(0. if mode=='replace' else b[val])
                score[key][val] = bias+t[val]@coef[1:]
                if name=='full':
                    score[mode+'_exchange'][val] = bias+x['roll'][val]@coef[1:]
    check(all(np.isfinite(v).all() for v in score.values()),'complete')
    return score,params,logs


def main(out, model, parent, integral):
    z,b,x = inputs(out, model, parent, integral)
    score,params,logs = learn(z,b,x)
    sha = save(out,'update.npz',**z,**{'design_'+k:v for k,v in x.items()},
               **{'logit_'+k:v for k,v in score.items()},
               **{'coef_'+k:np.stack(v) for k,v in params.items()})
    seal(out,files={'update.npz':sha},script=digest(Path(__file__)),parent=PARENT,
         model=pinned(out,model),integral=em.PIN,rows={k:v.tolist() for k,v in z.items()},
         logits={k:v.tolist() for k,v in score.items()},logs=logs,
         scope='M86 eligible actions only. No physical updates, holdout, or threshold tuning.')


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))

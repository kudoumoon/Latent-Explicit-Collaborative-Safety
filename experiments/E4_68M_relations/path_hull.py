"""M9a. Can the M8 proposals even express the M7 historical teacher?
OUT PREP CLOCK. Privileged feasibility only, never inference or training input.
"""
from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np
import torch

from experiments.E4_68F_relations.score import check, digest
from experiments.E4_68G_relations.feedback import seal
from experiments.E4_68I_convergence.bind import save
from . import ray_score as rs, transport_basis as tb
from .curve_fit import pinned
from .material_fit import CLOCK


def closest_path(p, y):
    """Euclidean projection on <=5 vertices. Enumerate faces and verify the normal cone."""
    n, _, m = p.shape
    check(p.shape[:2]==y.shape and 0 < m <= 5 and np.isfinite(p).all()
          and np.isfinite(y).all(), 'candidate paths')
    err = np.full(n, np.inf)
    best = np.zeros((n,m))
    for width in range(1,m+1):
        for ids in combinations(range(m),width):
            base = p[:,:,ids[0]]
            w = np.zeros((n,m))
            if width > 1:
                mat = p[:,:,ids[1:]]-base[:,:,None]
                coef = np.linalg.pinv(mat,rcond=1.e-12)@(y-base)[:,:,None]
                w[:,ids[1:]] = coef[:,:,0]
            w[:,ids[0]] = 1.-w.sum(-1)
            eligible = w.min(-1) >= -1.e-10
            w = np.maximum(w,0.)
            w /= w.sum(-1,keepdims=True)
            loss = ((np.einsum('nam,nm->na',p,w)-y)**2).sum(1)
            chosen = eligible & (loss < err)
            best[chosen], err[chosen] = w[chosen], loss[chosen]
    z = np.einsum('nam,nm->na',p,best)
    violation = np.einsum('na,nam->nm',y-z,p-z[...,None]).max()
    check(violation < 1.e-7 and np.allclose(best.sum(1),1.) and best.min() >= 0.,
          'convex feasibility certificate')
    return z,best,float(violation)


def score(p,y):
    low, high = p.min(-1),p.max(-1)
    shared, w, violation = closest_path(p,y)
    bound = np.clip(y,low,high)
    single = np.take_along_axis(p,((p-y[...,None])**2).sum(1).argmin(1)[:,None,None],
                                axis=-1)[...,0]
    check(((bound-y)**2).sum() <= ((shared-y)**2).sum()+1.e-8
          and ((shared-y)**2).sum() <= ((single-y)**2).sum()+1.e-8, 'error ordering')
    return dict(static=p[:,:,0],single=single,individual=bound,shared=shared),w,violation


def metrics(p,y,masks):
    values,w,violation = score(p,y)
    report = {}
    for name,m in masks.items():
        check(m.any(),'empty domain')
        report[name] = dict(n=int(m.sum()), no_choice=int(((np.ptp(p,-1)<1.e-9)&m).sum()),
                            outside=int(((np.abs(values['individual']-y)>1.e-8)&m).sum()),
                            rmse={key:float(np.sqrt(((v[m]-y[m])**2).mean()))
                                  for key,v in values.items()})
    return dict(summary=report,violation=violation),w,values


def main(out,prep,clock):
    check(pinned(out,clock)==CLOCK,'clock')
    meta = json.loads((clock/'done.json').read_bytes())
    check(digest(prep/'public.npz') == meta['public']
          and digest(clock/'material.npz')==meta['files']['material.npz'],'identity')
    with np.load(prep/'public.npz') as src:
        v = rs.r.estimate(src)
    with np.load(clock/'material.npz') as labels:
        h,i = np.where(labels['mask'])
        past = labels['past']
    check(len(h)==4065 and np.logical_and.reduce(list(v.mask.values()))[h,i].all(),
          'all proposals required')
    p = np.stack([rs.predictions(v,k)[h,:,i] for k in tb.PATHS],-1)
    y = np.concatenate([tb.clearance(*[torch.from_numpy(a[j:j+3]) for a in (
        v.point,past-v.point[:,None],v.plane,v.action)]).numpy()
        for j in range(0,len(v.point),3)])[h,:,i]
    static = p[...,0]
    inside = y < -rs.audit.TOL
    changed = inside != (static < -rs.audit.TOL)
    masks = dict(all=np.ones_like(y,bool),near=np.abs(y)<=tb.RADIUS,
                 crossing=changed, onset=inside & changed, release=~inside & changed)
    scores, cases = {}, dict(h=h,i=i,gaps=p,teacher=y)
    for kind,func in [('metres',lambda z: z),
                      ('proximity',lambda z: np.exp(-np.logaddexp(0.,z/tb.RADIUS)))]:
        scores[kind],cases[kind+'_weights'],values = metrics(func(p),func(y),masks)
        threshold = func(-rs.audit.TOL)
        for name,val in values.items():
            fire = val<threshold if kind=='metres' else val>threshold
            scores[kind].setdefault('disagreement',{})[name] = {
                k:int(((fire!=inside)&m).sum()) for k,m in masks.items()}
    cases_hash = save(out,'cases.npz',**cases)
    seal(out,clock=CLOCK,public=meta['public'],scores=scores,paths=tb.PATHS,
         files={'cases.npz':cases_hash},centres=len(i),
         scope='F3 privileged teacher. Fits use all 34 actions on a true active point. '
               'Individual clips each action independently. Shared fits one simplex. '
               'Single uses one path. Teacher is mirrored history, not future truth. '
               'No learned predictions, global decisions or independent validation.')


if __name__ == '__main__':
    main(*map(Path,sys.argv[1:]))

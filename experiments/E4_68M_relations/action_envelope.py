"""M81. Privileged train-side bound only. Never import into a predictor."""
from pathlib import Path
import sys

import numpy as np

from .action_sectors import anchors
from .leverage import check, digest, seal, load, OWNER
from . import event_witness as w


def state(lo, hi):
    return np.select([hi<-.001,lo>.001,(lo>=-.001)&(hi<=.001)], [0,1,2],default=3)


def envelope(gap,d,use):
    lo,hi = gap.transpose(2,0,1)
    check(np.isfinite(gap).all() and (lo<=hi).all() and use.any(-1).all(), 'intervals')
    violation = lo[:,:,None]-hi[:,None]-d
    worst = float(violation.max())
    check(worst<=1.e-10, 'incompatible intervals '+str((worst,np.unravel_index(violation.argmax(),d.shape))))
    lower = np.where(use,lo[:,None]-d,-np.inf)
    upper = np.where(use,hi[:,None]+d,np.inf)
    left,right = lower.argmax(-1), upper.argmin(-1)
    near = np.where(use,d,np.inf).argmin(-1)
    key = near[...,None]
    low,high = lower.max(-1),upper.min(-1)
    single = np.concatenate([np.take_along_axis(a,key,-1) for a in (lower,upper)],-1)
    check((low<=high+1.e-10).all() and (low<=hi+1.e-10).all() and (high>=lo-1.e-10).all(),
          'target excluded')
    return np.stack([low,high],-1),single,np.stack([left,right,near],-1)


def counts(gap,bounds,rows):
    lo,hi = bounds.transpose(2,0,1)
    actual = state(*gap.transpose(2,0,1))
    predicted = state(lo,hi)
    # Nonpenetration need not distinguish clearance from legal contact.
    cells = []
    for j in range(4):
        mask = rows & (actual==j)
        cells.append([int(mask.sum()),int((mask & (hi<-.001)).sum()),
                      int((mask & (lo>=-.001)).sum()),int((mask & (predicted==j)).sum()) if j<3 else 0])
    return cells


def main(out,data,owner,core):
    ids,public = w.ir.public_inputs(data)
    action = public['action'][ids].astype(float)
    with load(out,owner,OWNER) as y,w.ig.pp.artifact(out,core,w.PARENT,'physical.npz') as ref:
        check(np.array_equal(ids,y['ids']) and len(ids)==162 and np.array_equal(ids[:39],np.arange(39))
              and all(np.array_equal(y[k],ref[k]) for k in
                      ['ids','component','fold','linked','active_block','fixed_block','contact','y']),
              'verified training rows')
        gap = y['active_gap_m']
        truth = state(*gap.transpose(2,0,1))
        check(np.array_equal(np.array(['BLOCK','FREE','CONTACT','REVIEW'])[truth],y['active_status'])
              and np.array_equal(truth==0,y['active_block']), 'active status')
        z = {k:y[k] for k in ('component','fold','linked','quiet','active_block','fixed_block','contact')}
    check(z['linked'].sum()==73 and z['linked'][:39].all(), 'scope')
    d,sector,single,band = anchors(action)
    a = np.broadcast_to(np.arange(34),truth.shape)
    groups = dict(all=a>=0,request=a==0,stop=a==1,extended=a>=2,
                  f3=np.arange(162)[:,None]<39,extra=z['linked'][:,None] & (np.arange(162)[:,None]>=39),
                  outside=~z['linked'][:,None],missed=z['quiet']&z['active_block'],
                  contact=z['contact'])
    for j in range(8):
        groups['sector'+str(j)] = sector==j
    stats = {}
    z.update(ids=ids,action=action,sector=sector,gap=gap,truth=truth)
    for key,use in [('point',single),('sector',band)]:
        b,nearest,index = envelope(gap,d,use)
        z.update({key:b,key+'_near':nearest,key+'_index':index,key+'_mask':use})
        stats[key] = {k:dict(all=counts(gap,b,sel),near=counts(gap,nearest,sel),
                             different=int(((index[...,0]!=index[...,1]) & sel).sum()))
                      for k,sel in groups.items()}
        print(key,stats[key]['all'],stats[key]['request'],flush=True)
    check((z['point'][...,0]>=z['sector'][...,0]).all() and
          (z['point'][...,1]<=z['sector'][...,1]).all(),'support monotonicity')
    slack = d+gap[:,None,:,1]-gap[:,:,None,0]
    sha = w.save(out,'envelope.npz',**z)
    seal(out,files={'envelope.npz':sha},owner=OWNER,inputs=digest(data/'done.json'),core=w.PARENT,
         script=digest(Path(__file__)),sectors=digest(Path(__file__).with_name('action_sectors.py')),
         minimum=float(slack[d>1.e-6].min()),report=stats,
         scope='M24 privileged interval compatibility only. No learned predictor or decision.')


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))

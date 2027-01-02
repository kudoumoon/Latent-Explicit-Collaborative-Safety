"""C18. Keep initial trigger unchanged; compare late sensing and fail-closed deadlines."""
from pathlib import Path
import sys

import numpy as np

from . import extension as ext
from .renewal import prepare, masks, seg, d, require


def ready(job):
    q,length,axis,past,order,cover = prepare(job)
    if q < .675:
        cols = job[2]
        possible = seg.possible(tuple(axis),cols,np.c_[past,np.ones(len(past))])
        x,y = seg.expiry.masks()[:2]
        for v,nxt in [(q,.735),(.735,.75)]:
            pair = []
            for mask in masks(length,v,nxt):
                k = possible & mask
                pair.append(x[k,None]*axis+y[k,None]*np.array([-axis[1],axis[0]]))
            cover[v,nxt] = tuple(pair)
    return q,length,axis,past,order,cover


def deadlines(trace):
    """If a reply is late, brake at its already certified scheduled decision."""
    for j,step in enumerate(trace):
        if step['ms']>1000*(step['q']-step['t']):
            return trace[:j]+[dict(step,state='UNKNOWN',more=False,contact=False)]
    return trace


def execute(out,folder,fresh):
    from . import delayed_scene as sim
    start = seg.replay.load(folder,d.B1,'start',('initial','axes','grant','cols'))
    fields = ('q','sampled','columns','rows')
    raw = seg.replay.load(folder,d.B1,'requests',['live__'+k for k in fields])
    plan = {k:raw['live__'+k] for k in fields}
    source = seg.replay.load(fresh,seg.b.NEW,'measurement',('wide','axes'))
    require(np.array_equal(start['axes'],source['axes']),'same origin')
    jobs = d.contracts(start,plan,np.take_along_axis(source['wide'],start['cols'][...,None],axis=1))
    states = [ready(job) for job in jobs]
    seg.d.seal(out/'orders.npz',dict(rows=plan['rows'],cols=np.stack([s[4] for s in states])))
    logs = {}
    for scene in sim.BRANCHES:
        logs[scene] = {}
        for mode in ('regular','late'):
            runs,guarded = [],[]
            for job,state,(i,s,j) in zip(jobs,states,plan['rows'],strict=True):
                paid = []
                def read(t,q,cols):
                    require(t>=0. and (not paid or t>paid[-1]['q'])
                            and q>t and sum(len(p['z']) for p in paid)+len(cols)<=64,'receipt')
                    z = d.ranges(sim.read(int(i),scene,t,cols)[:,:2])
                    paid.append(dict(t=t,q=q,z=z.tolist()))
                    return z
                trace = ext.control(job,state,'rolling',read,late=mode=='late')
                require(not trace[-1]['more'] and len(trace)==len(paid),'decision')
                clean = deadlines(trace)
                runs.append(dict(trace=trace,paid=paid))
                guarded.append(dict(trace=clean,paid=paid[:len(clean)]))
            logs[scene][mode] = runs
            logs[scene][mode+'_guard'] = guarded
    for a,b in zip(logs['reverse']['regular'],logs['approach']['regular'],strict=True):
        require(a['paid']==b['paid'] and a['trace'][-1]['state']==b['trace'][-1]['state'],
                'earlier branch leak')
    d.dump(out/'replay.json',logs)
    ext.evaluate(out,start,plan,logs,sim)


if __name__=='__main__':
    execute(*map(Path,sys.argv[1:]))

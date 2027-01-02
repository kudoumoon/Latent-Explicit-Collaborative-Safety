"""Test runner for adaptive time slots and injected missed receipts."""
import sys
from pathlib import Path
import numpy as np
from .adaptive import adaptive
from .late import ready,deadlines,seg,d,require,ext

def execute(out,folder,fresh,compare=False):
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
        modes = (('regular','adaptive','simple','bounded','lost2','lost3') if compare else
                 ('regular','late','adaptive','late_second','late_third'))
        for mode in modes:
            runs,guarded = [],[]
            for job,state,(i,s,j) in zip(jobs,states,plan['rows'],strict=True):
                paid = []
                def read(t,q,cols):
                    require(t>=0. and (not paid or t>paid[-1]['q'])
                            and q>t and sum(len(p['z']) for p in paid)+len(cols)<=64,'receipt')
                    z = d.ranges(sim.read(int(i),scene,t,cols)[:,:2])
                    paid.append(dict(t=t,q=q,z=z.tolist()))
                    return z
                if mode in ('regular','late'):
                    trace = ext.control(job,state,'rolling',read,late=mode=='late')
                elif compare:
                    trace = adaptive(job,state,read,fail={'lost2':2,'lost3':3}.get(mode,0),
                                     bounded_stop=mode in ('bounded','lost2','lost3'),
                                     simple=mode=='simple')
                else:
                    trace = adaptive(job,state,read,fail={'adaptive':0,'late_second':2,'late_third':3}[mode])
                require(not trace[-1]['more'] and len(trace)==len(paid),'decision')
                clean = deadlines(trace)
                runs.append(dict(trace=trace,paid=paid))
                guarded.append(dict(trace=clean,paid=paid[:len(clean)]))
            logs[scene][mode] = runs
            if mode in ('regular','late'):
                logs[scene][mode+'_guard'] = guarded
    for a,b in zip(logs['reverse']['regular'],logs['approach']['regular'],strict=True):
        require(a['paid']==b['paid'] and a['trace'][-1]['state']==b['trace'][-1]['state'],
                'earlier branch leak')
    d.dump(out/'replay.json',logs)
    ext.evaluate(out,start,plan,logs,sim)


if __name__=='__main__':
    execute(*map(Path,sys.argv[1:4]),compare=sys.argv[4:]==['compare'])

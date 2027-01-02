"""C17. Separate controllers for an initial proof and strictly conditional remeasurement."""
import json
from pathlib import Path
import sys
from time import perf_counter_ns

import numpy as np

from . import arc
from .renewal import prepare, seg, c, d, require, renew, EPS

MODES = ('once','short','rolling')


def control(job,state,mode,read,late=False):
    q,length,axis,past,cols,cover = state
    require(mode in MODES and q<=.75 and (q<.675 or q==.75),'schedule')
    count = 64 if q==.75 or mode=='once' else 16
    first = q-.125
    scan = read(first,q,cols[:count])
    begin = perf_counter_ns()
    base = c.infer(job,cols[:count],scan)
    rec = arc.revisit(base,job,cols[:count],scan)
    result,contact = arc.update(base,rec,'gentle')
    scans = [(0.,past)]
    trace = []
    second,delay = (.735,.010) if late else (.70,.025)
    for t,v,nxt in [(first,q,second if q<.675 else None),
                    (second-delay,second,.75),(.75-delay,.75,None)]:
        if v!=q:
            count = 24
            scan = read(t,v,cols[:count])
            begin = perf_counter_ns()
        angle = d.THETA[cols[:count]]
        points = renew.CAMERA+scan[:,None]*np.c_[np.sin(angle),np.cos(angle)]
        scans.append((t,points))
        out = dict(state=result,contact=bool(contact),more=False)
        if v!=q or (mode=='rolling' and result=='UNKNOWN' and nxt is not None):
            extra = renew.certify(scans,axis,length,v,nxt,*cover[v,nxt],seg.expiry.HALF)
            out = extra
        out.update(t=t,q=v,count=count,ms=(perf_counter_ns()-begin)*1e-6)
        trace.append(out)
        if not out['more']:
            break
    return trace


def execute(out,folder,fresh):
    from . import delayed_scene as sim
    start = seg.replay.load(folder,d.B1,'start',('initial','axes','grant','cols'))
    fields = ('q','sampled','columns','rows')
    raw = seg.replay.load(folder,d.B1,'requests',['live__'+k for k in fields])
    plan = {k:raw['live__'+k] for k in fields}
    source = seg.replay.load(fresh,seg.b.NEW,'measurement',('wide','axes'))
    require(np.array_equal(start['axes'],source['axes']) and
            np.array_equal(renew.CAMERA,d.CAMERA) and d.V==renew.tc.SPEED,'sensor')
    old = np.take_along_axis(source['wide'],start['cols'][...,None],axis=1)
    jobs = d.contracts(start,plan,old)
    states = [prepare(job) for job in jobs]
    seg.d.seal(out/'orders.npz',dict(rows=plan['rows'],cols=np.stack([s[4] for s in states])))
    logs = {}
    for scene in sim.BRANCHES[:5]:
        logs[scene] = {}
        for mode in MODES:
            runs = []
            for job,state,(i,s,j) in zip(jobs,states,plan['rows'],strict=True):
                paid = []
                def read(t,q,cols):
                    require(t>=0. and (not paid or t>paid[-1]['q'])
                            and q>t and sum(len(p['z']) for p in paid)+len(cols)<=64,'receipt')
                    z = d.ranges(sim.read(int(i),scene,t,cols)[:,:2])
                    paid.append(dict(t=t,q=q,z=z.tolist()))
                    return z
                trace = control(job,state,mode,read)
                require(len(trace)==len(paid) and not trace[-1]['more'],'missing decision')
                runs.append(dict(trace=trace,paid=paid))
            logs[scene][mode] = runs
    d.dump(out/'replay.json',logs)
    evaluate(out,start,plan,logs,sim)


def evaluate(out,start,plan,logs,sim):
    rows,summary = [],{}
    for scene,arms in logs.items():
        summary[scene] = {}
        y = np.empty(start['initial'].shape,dtype='U12')
        for k in np.ndindex(y.shape):
            i,s,j = k
            c.scene_check(i,scene if scene in sim.sensor.SCENARIOS else 'fixed',
                          s,j,start['axes'][i,s],seg.d.LENGTHS[j])
            y[k] = d.labels(np.array(sim.gap(i,scene,s,j)))
        for mode,actions in arms.items():
            status = start['initial'].copy()
            cpu,stops,fees = [],[],[]
            tags,extra = 0,0
            for ids,rec in zip(plan['rows'],actions,strict=True):
                i,s,j = k = tuple(map(int,ids))
                trace = rec['trace']
                for step in trace:
                    stops.append(sim.gap(i,scene,s,j,step['q']))
                    cpu.append(step['ms'])
                    require(stops[-1]>=-EPS,'unsafe brake')
                last = trace[-1]
                status[k] = last['state']
                tags += last['contact']
                extra += len(trace)>1
                require(not last['contact'] or y[k]=='CONTACT','invalid contact')
                fees.append(sum(a['count'] for a in trace))
                rows.append(dict(scene=scene,mode=mode,history=i,side=s,prefix=j,truth=y[k],
                                 status=status[k],contact=int(last['contact']),paid=fees[-1],
                                 q=last['q'],brake=stops[-1]))
            counts = d.table(y,status)
            summary[scene][mode] = dict(counts=counts,confirmed=int(tags),extra=int(extra),
                paid=sum(fees),total=416*y.size+sum(fees),minimum_brake=min(stops),
                unresolved=sum(v for k,v in counts.items() if k.endswith('_UNKNOWN')),
                ms=np.percentile(cpu,[50,95,100]).tolist(),
                overdue=int(sum(a['ms']>1000*(a['q']-a['t']) for r in actions for a in r['trace'])))
    d.dump(out/'summary.json',summary)
    d.save_csv(out/'cases.csv',rows)
    require(all(not any(x['counts'][key] for key in
                        ('PENETRATION_PASS','FREE_REJECT','CONTACT_REJECT'))
                for g in summary.values() for x in g.values()), 'unsafe verdict')


if __name__=='__main__':
    if sys.argv[1]=='rescore':
        from . import delayed_scene as sim
        out,folder,parent = map(Path,sys.argv[2:])
        require(d.digest(parent/'replay.json')==
                '034c4010281646179521cb593b7deef71b9cd7dc5e3e1a065fc8a05cb5a928c3'
                and d.digest(parent/'orders.npz')==
                '133b5a678a47cf081a2ee35492c007e90190d8f0b148e06e4ba9a5283a4b52e3',
                'C17 original')
        start = seg.replay.load(folder,d.B1,'start',('initial','axes'))
        with np.load(parent/'orders.npz') as f:
            plan = dict(rows=f['rows'])
        require(np.array_equal(np.argwhere(start['initial']=='UNKNOWN'),plan['rows']),'order')
        evaluate(out,start,plan,json.loads((parent/'replay.json').read_bytes()),sim)
    else:
        execute(*map(Path,sys.argv[1:]))

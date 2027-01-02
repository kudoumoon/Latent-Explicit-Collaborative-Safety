"""C16 fixed payment rolling decisions. No simulator access in policy."""
from functools import lru_cache
import json
from pathlib import Path
import sys
from time import perf_counter_ns

import numpy as np

from .focus import c, d, seg, require, focus
from wms import renew
from wms.segment_certificate import brake_bound, live_cells
from wms.spatial import EPS

POLICIES = {'once125':(.125,False),'multi125':(.125,True),
            'once025':(.025,False),'multi025':(.025,True)}


def schedule(q, delay, multi):
    times = [(q,16),(.70,24),(.75,24)] if multi and q<.70 else [(q,64)]
    return [(v-delay,v,count) for v,count in times]


@lru_cache(None)
def masks(length,q,nxt):
    e = seg.expiry
    x,y = e.masks()[:2]
    active = live_cells(x,y,length,e.FREE,d.V,0.,q)
    stop = np.zeros(len(x),bool) if nxt is None else (
        brake_bound(x,y,length,nxt,d.V,start=q)<=e.FREE)
    return active,stop


def prepare(job):
    info,axis,cols,past = job[:4]
    q,length = info['decision'],info['length']
    xyz = np.c_[past,np.ones(len(past))]
    possible = seg.possible(tuple(axis),cols,xyz)
    x,y = seg.expiry.masks()[:2]
    def cells(active):
        k = possible & active
        return x[k,None]*axis+y[k,None]*np.array([-axis[1],axis[0]])
    cover = {}
    for policy,(delay,multi) in POLICIES.items():
        steps = schedule(q,delay,multi)
        for j,(_,v,_) in enumerate(steps):
            next_q = steps[j+1][1] if j+1<len(steps) else None
            if (v,next_q) not in cover:
                cover[v,next_q] = tuple(cells(mask) for mask in masks(length,v,next_q))
    order = focus(np.arange(len(d.THETA)),info['nearest_col'])
    return q,length,axis,past,order,cover


def execute(state,policy,read):
    q,length,axis,past,cols,cover = state
    steps = schedule(q,*POLICIES[policy])
    require(sum(count for _,_,count in steps)==64,'payment')
    scans,trace = [(0.,past)],[]
    for j,(t,v,count) in enumerate(steps):
        nxt = steps[j+1][1] if j+1<len(steps) else None
        depth = read(j,cols[:count],v)
        start = perf_counter_ns()
        angle = d.THETA[cols[:count]]
        points = renew.CAMERA+depth[:,None]*np.c_[np.sin(angle),np.cos(angle)]
        scans.append((t,points))
        decision = renew.certify(scans,axis,length,v,nxt,*cover[v,nxt],seg.expiry.HALF)
        trace.append(dict(**decision,t=t,q=v,count=count,ms=(perf_counter_ns()-start)*1e-6))
        if not decision['more']:
            break
    return trace


def simulate(out,folder,fresh):
    from experiments.E4_67C22_segment import sensor
    start = seg.replay.load(folder,d.B1,'start',('initial','axes','grant','cols'))
    fields = ('q','sampled','columns','rows')
    raw = seg.replay.load(folder,d.B1,'requests',['live__'+k for k in fields])
    plan = {k:raw['live__'+k] for k in fields}
    source = seg.replay.load(fresh,seg.b.NEW,'measurement',('wide','axes'))
    require(np.array_equal(source['axes'],start['axes']) and
            np.array_equal(renew.CAMERA,d.CAMERA) and d.V==renew.tc.SPEED, 'contract')
    old = np.take_along_axis(source['wide'],start['cols'][...,None],axis=1)
    jobs = d.contracts(start,plan,old)
    states = [prepare(job) for job in jobs]
    seg.d.seal(out/'orders.npz',dict(cols=np.stack([s[4] for s in states]),rows=plan['rows']))
    logs,payments = {},{}
    for scene in d.SCENES:
        logs[scene] = {}
        for policy in POLICIES:
            results,records = [],[]
            for (i,_,_),state in zip(plan['rows'],states,strict=True):
                slots = schedule(state[0],*POLICIES[policy])
                # All queries booked before launch; never present a later reply early.
                requests = [state[4][:n] for t,q,n in slots]
                depths = [d.ranges(sensor.observe(int(i),scene,t,c)[:,:2])
                          for (t,q,n),c in zip(slots,requests,strict=True)]
                def read(j,cols,v):
                    require(slots[j][1]==v and np.array_equal(requests[j],cols),'clock')
                    return depths[j]
                results.append(execute(state,policy,read))
                records.append(np.concatenate(depths))
            logs[scene][policy] = results
            payments[scene+'_'+policy] = np.stack(records)
    seg.d.seal(out/'receipts.npz',payments)
    d.dump(out/'trace.json',logs)
    score(out,start,plan,logs,folder)


def score(out,start,plan,logs,folder):
    from experiments.E4_67C22_segment import sensor
    truth = seg.replay.load(folder,d.B1,'scores',('gap',))
    rows,report = [],{}
    for branch,scene in enumerate(d.SCENES):
        report[scene] = {}
        y = d.labels(truth['gap'][branch])
        for policy,runs in logs[scene].items():
            state = start['initial'].copy()
            costs,receipts,brakes = [],[],[]
            tags = 0
            for ids,trace in zip(plan['rows'],runs,strict=True):
                i,s,j = map(int,ids)
                k = i,s,j
                c.scene_check(i,scene,s,j,start['axes'][i,s],seg.d.LENGTHS[j])
                for step in trace:
                    gap = sensor.gap(i,scene,s,j,step['q'])
                    brakes.append(gap)
                    require(gap>=-EPS,'unsafe brake')
                    costs.append(step['ms'])
                final = trace[-1]
                state[k] = final['state']
                require(not final['contact'] or y[k]=='CONTACT','wrong contact')
                tags += final['contact']
                receipts.append(sum(step['count'] for step in trace))
                rows.append(dict(scene=scene,arm=policy,history=i,side=s,prefix=j,truth=y[k],
                                 state=state[k],contact=int(final['contact']),q=final['q'],
                                 brake_gap=gap,used=receipts[-1],paid=64))
            report[scene][policy] = dict(counts=d.table(y,state),confirmed=tags,
                brake_min=min(brakes),calls=len(costs),used=sum(receipts),paid=len(receipts)*64,
                ms=np.percentile(costs,[50,95,100]).tolist(),
                missed_compute=sum(ms>POLICIES[policy][0]*1000 for ms in costs))
    d.save_csv(out/'cases.csv',rows)
    d.dump(out/'summary.json',report)
    require(all(not any(x['counts'][key] for key in
                        ('PENETRATION_PASS','FREE_REJECT','CONTACT_REJECT'))
                for g in report.values() for x in g.values()), 'unsafe verdict')


if __name__ == '__main__':
    simulate(*map(Path,sys.argv[1:]))

"""C30 and C33. Recompute all physical permissions with a paid ray ledger."""
from pathlib import Path
from time import perf_counter_ns
import sys

import numpy as np

from . import arc, bridge
from .adaptive import adaptive, c, d, require

# (probe size, continue if inconclusive, renewal counts, latest-only after authorization)
ARMS = {
    'base': (0, True, (24,24), False),
    'offer4': (4, True, (24,24), False),
    'offer8': (8, True, (24,24), False),
    'only4': (4, False, (24,24), False),
    'only8': (8, False, (24,24), False),
    'short': (0, True, (24,8), False),
    'align': (0, True, (24,8), True),
    'trim': (0, True, (24,24), True),
    'compact': (0, True, (8,8), False),
    'recent': (0, True, (8,8), True),
    'combo': (4, True, (8,8), True),
}


def earlier(job):
    from experiments.E4_67C22_segment import route
    info,axis,cols,past,mask,_,chosen = job
    q = info['decision']
    if q == .75:
        return None
    t = q-.155
    active = route.propagate(tuple(axis),info['prefix'],q,t,cols,
                             np.c_[past,np.ones(len(past))])
    return (dict(info,acquired=t),axis,cols,past,mask,active,chosen)


def permit(paid,t,q,cols):
    require(0. < t < q and (not paid or t>paid[-1]['q'])
            and sum(len(p['cols']) for p in paid)+len(cols)<=64, 'receipt')


def run(job,state,pre,arm,observe,*,selector=None):
    n,again,counts,latest = ARMS[arm]
    q,_,_,_,order,_ = state
    paid = []

    chosen = None

    def allocate():
        nonlocal chosen
        require(len(paid)>=2 and paid[-2]['q']==q and paid[-1]['q']<.75,'authorized suffix')
        chosen = np.asarray(selector(paid[-2],paid[-1]))
        return chosen

    def read(t,deadline,cols):
        permit(paid,t,deadline,cols)
        target = order[:len(cols)] if chosen is None else order[chosen]
        require(np.array_equal(cols,target),'ray order')
        z = d.ranges(observe(t,cols)[:,:2])
        paid.append(dict(t=t,q=deadline,cols=cols.tolist(),z=z.tolist()))
        return z

    probe = None
    if n and q<.75:
        t = pre[0]['acquired']
        z = read(t,t+.025,order[:n])
        begin = perf_counter_ns()
        rec = c.infer(pre,order[:n],z)
        v,tag = arc.update(rec,arc.revisit(rec,pre,order[:n],z),'gentle')
        ms = (perf_counter_ns()-begin)*1.e-6
        late = ms>25
        if late:
            v,tag = 'UNKNOWN',False
        probe = dict(state=v,contact=bool(tag),ms=ms,t=t,q=q,received=t+.025,
                     count=n,forced=late,more=False,next_q=None)
        if v!='UNKNOWN' or late or not again:
            return dict(probe=probe,paid=paid,trace=[probe])
    trace = adaptive(job,state,read,bounded_stop=True,first_cols=order[:64 if q==.75 else 8],
                     renewal=counts,latest=latest,
                     subset=allocate if selector is not None else None)
    if probe:
        trace[0]['count'] += n
    require(sum(x['count'] for x in trace)==sum(len(p['cols']) for p in paid)
            and not trace[-1]['more'],'unbilled')
    return dict(probe=probe,paid=paid,trace=trace)


def execute(out,folder,fresh):
    from . import delayed_scene as sim
    start,plan,jobs,states = bridge.prepare(folder,fresh)
    pre = [earlier(job) for job in jobs]
    d.dump(out/'schedule.json',dict(arms=ARMS,rows=plan['rows'].tolist()))
    logs = {}
    for scene in sim.BRANCHES:
        logs[scene] = {}
        for mode in ARMS:
            batch = []
            for job,state,early in zip(jobs,states,pre,strict=True):
                def observe(t,cols):
                    return sim.read(job[0]['history'],scene,t,cols)
                batch.append(run(job,state,early,mode,observe))
            logs[scene][mode] = batch
        print(scene, flush=True)
    d.dump(out/'replay.json',logs)
    from .receipts import summarize
    d.dump(out/'timing.json',summarize(logs))
    bridge.ext.evaluate(out,start,plan,logs,sim)


if __name__ == '__main__':
    execute(*map(Path,sys.argv[1:]))

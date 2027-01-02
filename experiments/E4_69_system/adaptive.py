"""Decision at a certified deadline. One stream of paid, causal measurements."""
from time import perf_counter_ns

import numpy as np

from . import arc
from .renewal import c,d,renew,require,seg


def adaptive(job,state,read,fail=0,*,bounded_stop=False,simple=False,first_cols=None,
             renewal=(24,24), latest=False, subset=None):
    q,length,axis,past,order,cover = state
    require(fail in (0,2,3) and (q<.675 or q==.75),'dispatch')
    require(renewal in ((24,24),(24,8),(8,8)), 'renewal cost')
    if latest or renewal != (24,24):
        require(np.array_equal(first_cols,order[:64 if q==.75 else 8])
                and len(set(order[:24]))==24, 'same ordered ray prefixes')
    require(subset is None or (latest and renewal==(8,8)), 'terminal selection')
    final_cols = None
    scans,trace = [(0.,past)],[]
    t = q-.125
    for j in (1,2,3):
        count = (64 if q==.75 else 16) if j==1 else renewal[j-2]
        cols = order[:count]
        if j == 1 and first_cols is not None:
            cols = first_cols
            count = len(cols)
            require(cols.ndim == 1 and cols.dtype.kind in 'iu'
                    and count in ((64,) if q == .75 else (4, 8, 16))
                    and len(np.unique(cols)) == count
                    and np.all((cols >= 0) & (cols < len(d.THETA))), 'first scan')
        if j==3 and final_cols is not None:
            cols = final_cols
            count = len(cols)
        obs = read(t,q,cols)
        begin = perf_counter_ns()
        budget = 1000*(q-t)
        expired = dict(state='UNKNOWN',contact=False,more=False)
        next_q = None
        if fail==j:
            out = expired.copy()
        else:
            angle = d.THETA[cols]
            scans.append((t,renew.CAMERA+obs[:,None]*np.c_[np.sin(angle),np.cos(angle)]))
            if j==1:
                base = c.infer(job,cols,obs)
                state1,tag = arc.update(base,arc.revisit(base,job,cols,obs),'gentle')
                out = dict(state=state1,contact=bool(tag),more=False)
                if state1=='UNKNOWN' and q<.675:
                    # Both tests use only the first measurement and precomputed departure grids.
                    for target in ((.70,) if simple and q!=.625 else (.735,.70)):
                        out = renew.certify(scans,axis,length,q,target,*cover[q,target],seg.expiry.HALF,
                                            bounded_stop=bounded_stop)
                        if out['more'] or out['state']!='UNKNOWN':
                            if out['more']:
                                next_q = target
                            break
            else:
                target = .75 if j==2 else None
                out = renew.certify(scans,axis,length,q,target,*cover[q,target],seg.expiry.HALF,
                                            bounded_stop=bounded_stop)
                if out['more']:
                    next_q = target
        if j == 2 and next_q is not None and latest:
            # Retain departure plus the eight recent rays only after authorization.
            kept = np.arange(8)
            if subset is not None:
                # Selection and copying are charged inside the second response window.
                kept = np.asarray(subset())
                require(kept.shape==(4,) and kept.dtype.kind in 'iu'
                        and np.all(kept[1:]>kept[:-1]) and 0<=kept[0] and kept[-1]<8,
                        'unaligned final subset')
                final_cols = cols[kept]
            scans = [scans[0], (t,scans[-1][1][kept].copy())]
        ms = (perf_counter_ns()-begin)*1e-6
        if ms>budget or j==fail:
            out,next_q = expired.copy(),None
        trace.append(dict(**out,t=t,q=q,count=count,ms=ms,forced=j==fail,next_q=next_q))
        if next_q is None:
            return trace
        if j==1:
            lag = .010 if next_q==.735 else .025
        require(next_q-lag>q,'must book after current decision')
        t,q = next_q-lag,next_q
    raise RuntimeError('unfinished schedule')

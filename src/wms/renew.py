"""Continuous renewal for the C8 separated-post sensor contract only."""
from itertools import combinations

import numpy as np

from . import track_certificate as tc
from .paired_arc import paired
from .segment_certificate import brake_bound
from .spatial import Body, EPS
from .safemove import require

ACCEL = .02


def common_radius(a, b, x, y, dt):
    """Bound inter-scan displacement using equal-radius chords, not point identity."""
    delta = b.center-a.center
    error = a.error+b.error
    if x.shape != y.shape:
        return delta,error
    mask = ((np.linalg.norm(x-a.center,axis=1) < .10)
            & (np.linalg.norm(y-b.center,axis=1) < .10))
    if mask.sum() < 2:
        return delta,error
    normal = (x[mask]+y[mask]-a.center-b.center)/2
    move = y[mask]-x[mask]
    rhs = np.sum(normal*move,axis=1)
    fit, _, rank, singular = np.linalg.lstsq(normal,rhs,rcond=None)
    if rank < 2 or singular[-1] <= 1e-10:
        return delta,error
    maximum = min(tc.SPEED*dt,np.linalg.norm(delta)+error)
    bound = 2*tc.ERROR*np.linalg.norm(normal,axis=1)+(error/2+tc.ERROR)*(
        np.linalg.norm(move,axis=1)+maximum+2*tc.ERROR)
    radius = (np.linalg.norm(normal@fit-rhs)+np.linalg.norm(bound)+1e-13)/singular[-1]+tc.GUARD
    return (fit,float(radius)) if radius < error else (delta,error)


def motion_gap(a,b,x,y,u,t,q,action):
    require(0 <= u < t < q <= .75, 'time order')
    step,err = common_radius(a,b,x,y,t-u)
    velocity = step/(t-u)
    rel = action-velocity
    offset = b.center-t*velocity
    k = q if rel@rel==0 else np.clip(offset@rel/(rel@rel),q,1.)
    gap = np.linalg.norm(offset-k*rel)-Body.radius-b.radius
    width = (2*b.error+tc.ERROR+tc.GUARD+(1-t)*err/(t-u)+.5*ACCEL*(1-t)*(1-u))
    return float(gap-width),float(gap+width)


def displacement_rate(a,b,u,t):
    """For t <= s <= 1, displacement from t is no larger than rate * (s-t)."""
    require(0<=u<t<=1, 'observation time')
    dist = np.linalg.norm(b.center-a.center)+a.error+b.error+tc.GUARD
    return min(tc.SPEED,dist/(t-u)+.5*ACCEL*(1-u)+tc.GUARD)


def fits(scans,action,q):
    # A candidate source may be evidenced by several different time pairs.
    for (u,x),(t,y) in combinations(scans,2):
        old,now = paired(x,y,CAMERA,t-u) if t-u<=.625 else (tc.disks(x,CAMERA),tc.disks(y,CAMERA))
        for b in now:
            a = tc.partner(b,old,t-u)
            if a is not None:
                yield b,t,motion_gap(a,b,x,y,u,t,q,action),displacement_rate(a,b,u,t)


CAMERA = np.array([0.,-.3])


def can_wait(disk,t,axis,length,q,nxt,rate=tc.SPEED):
    x = disk.center@axis
    y = disk.center@np.array([-axis[1],axis[0]])
    require(0 <= rate <= tc.SPEED and t<q<nxt, "stop envelope")
    gap = brake_bound(x,y,length,nxt,rate,start=q)+rate*t
    return gap-Body.radius-disk.radius-2*disk.error-tc.ERROR-tc.GUARD >= -EPS


def certify(scans,axis,length,q,nxt,live,stop,half,*,bounded_stop=False):
    """live and stop are separate departure-time sets of possible inscribed disk centers."""
    require(scans[0][0]==0 and all(u<t for (u,_),(t,_) in zip(scans,scans[1:]))
            and scans[-1][0]<q<=.75 and (nxt is None or q<nxt<=.75), 'causality')
    left = np.ones(len(live),bool)
    unsafe_stop = np.ones(len(stop),bool)
    hit = contact = False
    intervals = []
    for disk,t,(lo,hi),rate in fits(scans,axis*length,q):
        # Every departure cell in this ball belongs to this post or is empty.
        limit = tc.ISOLATION-half-disk.error-t*tc.SPEED-tc.GUARD
        intervals.append([t,lo,hi])
        hit |= hi < -EPS
        contact |= hi <= EPS
        if lo >= -EPS:
            left &= np.linalg.norm(live-disk.center,axis=1) >= limit
        if nxt is not None and can_wait(disk,t,axis,length,q,nxt,
                                        rate if bounded_stop else tc.SPEED):
            unsafe_stop &= np.linalg.norm(stop-disk.center,axis=1) >= limit
    require(not (hit and not left.any()), 'opposing certificates')
    status = 'REJECT' if hit else 'UNKNOWN' if left.any() else 'PASS'
    return dict(state=status,contact=bool(contact and status=='PASS'),
                more=bool(nxt is not None and not unsafe_stop.any() and status=='UNKNOWN'),
                live=int(left.sum()), brake=int(unsafe_stop.sum()), intervals=intervals)

"""Simulator-side evaluation only. Quadratic trajectories for two delayed motion branches."""
import numpy as np
from .core import require
from experiments.E4_67C22_segment import sensor

BRANCHES = ('inward','fixed','outward','approach','depart','reverse')


def read(history,scene,t,cols):
    require(scene in BRANCHES and 0 <= t <= 1,'scene')
    if scene in ('approach','depart','reverse'):
        reverse = scene=='reverse'
        scene = 'inward' if scene!='depart' else 'outward'
        # Rendering is position only. d = 0.5 * .02 * (t-.5)^2 = .1 * phase.
        t = .1*max(0.,t-.5)**2-(.2*max(0.,t-.725)**2 if reverse else 0.)
    return sensor.observe(history,scene,t,cols)


def minimum(c,b,a,left,right):
    """Minimum Euclidean separation over one absolute-time polynomial piece."""
    roots = np.roots([2*(a@a),3*(b@a),b@b+2*(a@c),b@c])
    t = np.r_[left,right,roots.real.clip(left,right)][:,None]
    return np.linalg.norm(c+t*(b+t*a),axis=1).min()


def gap(i,scene,s,j,q=None):
    require(scene in BRANCHES and (q is None or 0 <= q <= .75),'stop domain')
    world,sides = sensor._history(i)
    step = sensor.LENGTHS[j]*world.axes[s]
    knots = sorted({0.,.5,1.} if q is None else {0.,.5,q,q+.25,1.})
    if scene=='reverse':
        knots = sorted(set(knots+[.725]))
    answer = np.inf
    for left,right in zip(knots,knots[1:]):
        for center,radius,side in zip(world.centers,world.radii,sides,strict=True):
            unit = world.axes[side]
            b = dict(inward=-.1,outward=.1,fixed=0.,approach=0.,depart=0.,reverse=0.)[scene]*unit
            a = np.zeros(2)
            c = center.copy()
            if left>=.5 and scene in ('approach','depart','reverse'):
                a = (-.01 if scene!='depart' else .01)*unit
                c += .25*a
                b -= a
            if scene=='reverse' and left>=.725:
                a += .02*unit
                b -= 2*.725*.02*unit
                c += .725**2*.02*unit
            if q is None or left<q:
                b -= step
            elif left < q+.25:
                # User position is step * (t - 2*(t-q)^2).
                a += 2*step
                b -= (1+4*q)*step
                c += 2*q*q*step
            else:
                c -= (q+.125)*step
            answer = min(answer,minimum(c,b,a,left,right)-radius-sensor.Body.radius)
    if scene in sensor.SCENARIOS:
        require(abs(answer-sensor.gap(i,scene,s,j,q))<1e-10,'analytic disagreement')
    return float(answer)

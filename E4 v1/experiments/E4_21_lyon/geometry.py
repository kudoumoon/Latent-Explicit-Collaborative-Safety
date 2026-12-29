"""Planar counterfactual geometry in metres, local +x forward, +y left."""
import numpy as np

from experiments.E4_02_history.analyze import check


def norm(x):
    return np.linalg.norm(x, axis=-1)


def local(delta, heading):
    c, s = np.cos(heading), np.sin(heading)
    x, y = np.moveaxis(delta, -1, 0)
    return np.stack((c*x+s*y, c*y-s*x), axis=-1)


def segments(p, q):
    v = q-p
    vv = np.sum(v*v, -1)
    t = np.clip(-np.sum(p*v, -1)/(vv+(vv == 0)), 0., 1.)
    return norm(p+v*t[..., None])


def distance(x):
    return segments(x[..., :-1, :], x[..., 1:, :]).min(-1)


def halfplanes(points, angle):
    theta = np.deg2rad(angle)
    x, y = np.moveaxis(points, -1, 0)
    a, b = x*np.sin(theta), y*np.cos(theta)
    return np.stack((a-b, a+b), -1)


def point_cone(points, angle):
    """Distance to a solid closed wedge with axis +x, half-angle below pi/2."""
    x, y = np.moveaxis(points, -1, 0)
    theta = np.deg2rad(angle)
    along = x*np.cos(theta)+abs(y)*np.sin(theta)
    outside = abs(y)*np.cos(theta)-x*np.sin(theta)
    return np.where(along <= 0, norm(points), np.maximum(0., outside))


def cone(points, angle=45.):
    """Disjoint segment and wedge are closest at a segment endpoint or the vertex."""
    h = halfplanes(points, angle)
    a, b = h[..., :-1, :], h[..., 1:, :]
    enters = (a < 0) & (b >= 0)
    leaves = (a >= 0) & (b < 0)
    t = np.divide(a, a-b, where=enters | leaves, out=np.zeros_like(a))
    overlap = (np.where(enters, t, 0.).max(-1) <= np.where(leaves, t, 1.).min(-1)+1e-12)
    inside = (~np.any((a < 0) & (b < 0), -1) & overlap).any(-1)
    d = np.minimum(distance(points), point_cone(points, angle).min(-1))
    return np.where(inside, 0., d)


def to_contact(path):
    """Truncate a single penetrating polyline at its first circle touch, including grazing."""
    d = segments(path[:-1], path[1:])
    i = int(np.flatnonzero(d <= .4+1.e-12)[0])
    a = path[i]
    v = path[i+1]-a
    vv = float(v @ v)
    check(vv > 0 and norm(a) > .4-1e-12, 'first hit')
    closest = -float(a @ v)/vv
    lateral = a+closest*v
    root = closest-np.sqrt(max(0., .4**2-float(lateral @ lateral))/vv)
    check(-1e-7 <= root <= 1.+1e-7, 'root')
    point = a+np.clip(root, 0., 1.)*v
    check(abs(norm(point)-.4) < 1.e-8, 'touch error')
    return np.concatenate((path[:i+1], point[None])), float((i+root)/10)


def candidates():
    t = np.arange(11)/10.
    offset = .35*(1-abs(2*t-1))
    return np.stack([np.column_stack((t, sign*offset)) for sign in (1., -1.)])


def state(d):
    return np.where(d < .399, 'P', np.where(d > .401, 'F', 'C'))


def forecast(past, visible):
    """Targets at -1 and -0.5 in the current camera basis, with perfect identity."""
    a, b = past[:, 0], past[:, 1]
    last = np.where(visible[:, 1, None], b, a)
    t = np.arange(11)/10.
    paths = candidates()
    frozen = distance(last[:, None, None]-paths[None])
    predicted = np.full((len(past), 2), 'U')
    both = visible.all(-1)
    # Incomplete tracks do not enter the velocity fit.
    track = b[both, None]+2.*(b[both]-a[both])[:, None]*(.5+t)[None, :, None]
    predicted[both] = state(distance(track[:, None]-paths[None]))
    return state(frozen), predicted

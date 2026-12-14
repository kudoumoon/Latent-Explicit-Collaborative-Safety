"""Level capsule versus observed vertical faces spanning the capsule axis."""
from math import atan2, nextafter, cos, hypot, pi, sin, sqrt, acos

from .geometry import segment_aabb_hit
from .trajectory import predict

EPS = .001


def state(gap):
    return 'PENETRATION' if gap < -EPS else 'FREE' if gap > EPS else 'CONTACT'


def gap(x, y, face):
    u, low, high = face
    return hypot(x-u, max(low-y, y-high, 0))


def sweep_distance(cmd, face):
    (x, y, _), heading, speed, yaw, duration = cmd
    u, low, high = face
    dx, dy = cos(heading), sin(heading)
    if yaw == 0:
        # Interior projection onto the face, or closest approach to an endpoint.
        candidates = [0, speed*duration]
        if dx:
            candidates.append((u-x)/dx)
        candidates.extend((u-x)*dx + (v-y)*dy for v in (low, high))
        return min(gap(x+t*dx, y+t*dy, face) for t in candidates
                   if 0 <= t <= speed*duration)

    signed = speed/yaw
    cx, cy = x-signed*dy, y+signed*dx
    r = abs(signed)
    if not r:
        return gap(x, y, face)
    start = atan2(y-cy, x-cx)
    turn = yaw*duration
    # Interior extrema of x, face crossings, radial minima to the two ends.
    angles = [0, pi, atan2(low-cy, u-cx), atan2(high-cy, u-cx)]
    if abs(u-cx) <= r:
        angle = acos((u-cx)/r)
        angles.extend([angle, -angle])
    direction = 1 if turn > 0 else -1
    valid = [a for a in angles if ((a-start)*direction) % (2*pi) <= abs(turn)]
    return min(gap(cx+r*cos(a), cy+r*sin(a), face)
               for a in [start, start+turn, *valid])


def verify(method, cmd, radius, faces):
    _, _, speed, yaw, duration = cmd
    if method == 'sweep':
        return state(min(sweep_distance(cmd, f) for f in faces)-radius)
    if method in ('1m', '5cm'):
        step = 1 if method == '1m' else .05
        path = predict(*cmd, dt_s=step/speed if speed else duration)
        return state(min(gap(x, y, f) for x, y, _ in path for f in faces)-radius)
    if method != 'slab':
        raise ValueError(method)
    # Sagitta <= v |yaw| dt^2 / 8.
    dt = min(.05, sqrt(.0008/(speed*abs(yaw)))) if speed*yaw else .05
    path = predict(*cmd, dt_s=dt)
    for d, label in [(radius-EPS, 'PENETRATION'), (radius+EPS, 'CONTACT')]:
        for u, low, high in faces:
            lo, hi = [u-d, low-d], [u+d, high+d]
            if label == "PENETRATION":
                lo, hi = ([nextafter(a, b) for a, b in zip(side, other)]
                          for side, other in ((lo, hi), (hi, lo)))
            if any(segment_aabb_hit(a[:2], b[:2], lo, hi)
                   for a, b in zip(path, path[1:])):
                return label
    return 'FREE'

"""M15c. Public depth cues for straight candidate sweeps on the F3 motion plane.

Each feature array is [history, candidate, column]. NAMES gives column order.
Lengths and gaps are metres. Fractions describe sampled centres or probes only.
Missing ranges, unobserved space and stable returns cannot certify safe motion.
"""
import numpy as np

from experiments.E4_68F_relations.relook import FRAMES, PATCHES, RADIUS, check, motion_basis

HALF_AXIS = .30
TOL = .001
SURFACE = ('gap_m', 'penetration', 'penetration_fraction', 'near_fraction',
           'first_gap_m', 'second_gap_m', 'first_penetration', 'second_penetration',
           'retained_fraction', 'missing')
GROUPS = ('axis', 'front', 'sides', 'caps')
STATES = ('in_view', 'return', 'before_return', 'behind_return')
NAMES = dict(action=('unit_x', 'unit_y', 'unit_z', 'length_m'), single=SURFACE, stable=SURFACE,
             coverage=tuple(g+'_'+s for g in GROUPS for s in STATES))
LAYOUT = tuple(i for i, key in enumerate(NAMES['coverage']) if key.endswith('_in_view'))


def observations(public):
    """The point, plane and action calculation of ray_motion.estimate using I7 frames only."""
    check(np.allclose(public['pose'][:, FRAMES], np.eye(4), atol=1.e-8, rtol=0),
          'stationary camera required')
    action = public['action'].astype(float)
    k = public['k'].astype(float)
    z = public['z'][:, FRAMES].reshape(len(action), 3, PATCHES).astype(float)
    valid = public['valid'][:, FRAMES].reshape(z.shape)
    check(valid.dtype == bool and np.isfinite(z).all() and (z >= 0).all()
          and np.array_equal(valid, z > 0), 'depth validity')
    basis = np.stack([motion_basis(row) for row in action])
    plane = basis @ basis.transpose(0, 2, 1)
    vertical = np.cross(basis[:, :, 0], basis[:, :, 1])
    y, x = np.divmod(np.arange(PATCHES), 52)
    pixel = np.stack((12*x+6, 12*y+6, np.ones_like(x)), -1)
    point = z[:, -1, :, None]*(pixel @ np.linalg.inv(k).transpose(0, 2, 1))
    stable = valid.all(1) & (np.ptp(z, axis=1) <= TOL)
    return point, plane, action, vertical, k, z[:, -1], stable


def distances(point, plane, action):
    """Distance to the vertical capsule axis along each half of a straight segment."""
    horizontal = point @ plane
    above = np.maximum(np.linalg.norm(point-horizontal, axis=-1)-HALF_AXIS, 0.)
    length2 = np.sum(action**2, axis=-1, keepdims=True)
    dot = action @ horizontal.T
    time = np.divide(dot, length2, out=np.zeros_like(dot), where=length2 > 0)

    def segment(lo, hi):
        delta = horizontal[None]-np.clip(time, lo, hi)[..., None]*action[:, None]
        return np.sqrt(np.sum(delta**2, axis=-1)+above**2)
    return segment(0., .5), segment(.5, 1.)


def surface(first, second, keep):
    """Near means within one extra radius of the body. Fractions use retained centres."""
    n = int(keep.sum())
    if n == 0:
        # Explicit missing bit distinguishes a numeric placeholder from measured contact.
        result = np.zeros((len(first), len(SURFACE)))
        result[:, -1] = 1.
        return result
    a, b = first[:, keep], second[:, keep]
    d = np.minimum(a, b)
    touch = RADIUS-TOL
    return np.column_stack((d.min(1)-RADIUS, (d < touch).any(1), (d < touch).mean(1),
                            (d <= 2*RADIUS).mean(1), a.min(1)-RADIUS, b.min(1)-RADIUS,
                            (a < touch).any(1), (b < touch).any(1),
                            np.full(len(d), n/len(keep)), np.zeros(len(d))))


def visibility(probes, k, depth):
    """Project probes to 12-pixel cells. Every fraction uses all probes in that group."""
    image = probes @ k.T
    z = probes[..., 2]
    uv = np.divide(image[..., :2], z[..., None], out=np.zeros_like(image[..., :2]),
                   where=z[..., None] > 0.)
    inside = (z > 0.) & ((uv >= 0.) & (uv < (624., 360.))).all(-1)
    x, y = np.floor(uv[inside]/12).astype(int).T
    observed = np.zeros_like(z)
    observed[inside] = depth[52*y+x]
    measured = observed > 0
    states = (inside, measured, measured & (z < observed-TOL), measured & (z > observed+TOL))
    return np.stack(states, axis=-1).mean(1)


def coverage(action, unit, vertical, k, depth):
    """Axis midpoint, leading edge, lateral edges and cap tips at each quarter step.

    At STOP the two direction-dependent offsets collapse to the camera origin.
    Paired offsets cancel the arbitrary sign of the plane normal.
    """
    axis = action[:, None]*np.array([.25, .5, .75, 1.])[None, :, None]
    front = axis+RADIUS*unit[:, None]
    lateral = RADIUS*np.cross(vertical, unit)[:, None]
    height = (HALF_AXIS+RADIUS)*vertical
    probes = (axis, front, np.concatenate((axis-lateral, axis+lateral), axis=1),
              np.concatenate((axis-height, axis+height), axis=1))
    return np.concatenate([visibility(p, k, depth) for p in probes], axis=-1)


def features(public):
    point, plane, action, vertical, k, depth, stable = observations(public)
    length = np.linalg.norm(action, axis=-1, keepdims=True)
    unit = np.divide(action, length, out=np.zeros_like(action), where=length > 0)
    single, persistent, probes = [], [], []
    for h in range(len(action)):
        first, second = distances(point[h], plane[h], action[h])
        single.append(surface(first, second, depth[h] > 0))
        persistent.append(surface(first, second, stable[h]))
        probes.append(coverage(action[h], unit[h], vertical[h], k[h], depth[h]))
    result = dict(action=np.concatenate((unit, length), axis=-1), single=np.stack(single),
                  stable=np.stack(persistent), coverage=np.stack(probes))
    check(all(v.shape == (*action.shape[:2], len(NAMES[key])) and np.isfinite(v).all()
              for key, v in result.items()), 'public feature fields')
    return result

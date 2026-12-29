"""Static AABB worlds at 5 Hz. Candidate geometry never depends on the scene."""
import numpy as np

from experiments.E2_08_memory.scenes import _ROOM, _SENSOR, _add_box, _clearance


SEEDS = tuple(range(40801, 40817))
WORLDS = ('empty', 'near', 'far', 'both', 'contact')
_Y = (-1., -.86, -.72, -.58, -.44, -.30, -.16, -.02, .10, .18, .12, .06, 0.)
_TURN = (0, -15, -30, -45, -45, -30, -10, 10, 30, 45, 35, 15, 0)


def paths():
    """Each side has one shared endpoint and three fixed routes."""
    routes = {}
    for name, sign in [('L', -1), ('R', 1)]:
        start = [0., 0., 1.]
        end = [sign*.96, 0., 1.]
        routes[name+'0'] = np.array([start, end])
        for j, y in enumerate((.18, -.18), 1):
            routes[name+str(j)] = np.array([start, [sign*.48, y, 1.], end])
    return routes


def generate(seed, world):
    """Yaw is measured in degrees counterclockwise from +X, as in E2.15."""
    if world not in WORLDS:
        raise ValueError(world)
    turn = int(np.random.default_rng([seed, 40801]).choice([-1, 1]))
    poses = [[0., y, 90.+turn*angle] for y, angle in zip(_Y, _TURN)]
    orientation = np.random.default_rng([seed, 21502])
    phase = orientation.uniform(0., 2*np.pi)
    pitch = orientation.uniform(5., 15.) * np.sin(phase + np.pi*np.arange(13)/7)
    rng = np.random.default_rng(seed)
    solids = []
    for side in (-1, 1):
        front = 1.16 if world == 'contact' else 1.18
        a, b = sorted((side*front, side*1.25))
        solids.append([a, -.13, 0., b, .13, 1.90])
        y_sign = int(rng.choice([-1, 1]))
        # Always draw both rails. Removing one never changes the other.
        for label, low, direction in [('near', .43, y_sign), ('far', .69, -y_sign)]:
            x, y, h = rng.uniform([low, .105, .535], [low+.05, .170, .575]).tolist()
            x0, x1 = sorted((side*x, side*(x+.10)))
            y0, y1 = sorted((direction*y, direction*(y+.05)))
            if world in (label, 'both'):
                solids.append([x0, y0, 0., x1, y1, h])
    return dict(seed=int(seed), world=world, poses=poses, pitch=pitch.tolist(), solids=solids)


def render(meta):
    """Match E2.15-D02's TinyRenderer calibration. Return measurements only."""
    import pybullet as pb
    from wms.camera import capture

    if len(meta['poses']) != 13 or len(meta['pitch']) != 13:
        raise ValueError('expected a 13-frame history')
    client = pb.connect(pb.DIRECT)
    if client < 0:
        raise RuntimeError('PyBullet DIRECT connection failed')
    frames = []
    try:
        for box in (*_ROOM, *meta['solids']):
            _add_box(pb, client, box)
        for (x, y, yaw), angle in zip(meta['poses'], meta['pitch']):
            eye = [x, y, 1.]
            a = np.deg2rad(yaw)
            target = [x+np.cos(a), y+np.sin(a), 1.+np.tan(np.deg2rad(angle))]
            raw = capture(client, eye, target, **_SENSOR)
            frame = {k: raw[k] for k in ('rgb', 'valid', 'depth', 'K', 'camera_to_world')}
            frame['K'][:2, 2] = (40., 29.)
            frame['camera_to_world'][:3, 3] = eye
            frames.append(frame)
    finally:
        pb.disconnect(physicsClientId=client)
    return frames


def _sample_gap(path, boxes):
    """Independent pointwise capsule distance at spacing at most 0.25 mm."""
    samples = []
    for p, q in zip(path[:-1], path[1:]):
        n = max(1, int(np.ceil(np.linalg.norm(q-p)/.00025)))
        samples.append(np.linspace(p, q, n+1))
    points = np.concatenate(samples)
    best = np.inf
    for box in boxes:
        lo, hi = np.asarray(box).reshape(2, 3)
        center = (lo + hi)/2
        extent = (hi - lo)/2 + [0., 0., .30]
        x, y, z = (np.abs(points-center) - extent).T
        outside = np.hypot(np.hypot(x.clip(min=0.), y.clip(min=0.)), z.clip(min=0.))
        inside = np.minimum(0., np.maximum(np.maximum(x, y), z))
        best = min(best, float((outside+inside).min()))
    return best - .20


def truth(meta, paths):
    """Label after prediction. Compare values before applying the 1 mm contact band."""
    boxes = (*_ROOM, *meta['solids'])

    def verified(path):
        path = np.asarray(path, dtype=float)
        exact = _clearance(path, boxes)
        sampled = _sample_gap(path, boxes)
        # Signed clearance is 1-Lipschitz. Each interior point is within half a step.
        if not -1e-12 <= sampled - exact <= .000126:
            raise ValueError(('clearance mismatch', exact, sampled))
        return exact

    executed = np.array([[x, y, 1.] for x, y, _ in meta['poses']])
    if len(executed) != 13 or verified(executed) <= .001:
        raise ValueError('missing or obstructed executed prefix')
    if any(not np.array_equal(path[0], executed[-1]) for path in paths.values()):
        raise ValueError('proposal origin differs from observed endpoint')
    return {cid: verified(path) for cid, path in paths.items()}

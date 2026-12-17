"""E4.09 motion histories. Only measured fields are returned by render()."""
import numpy as np

from experiments.E2_08_memory.scenes import _ROOM, _SENSOR, _add_box, _clearance
from experiments.E4_08_retrieval.scene import _sample_gap


SEEDS = tuple(range(40901, 40913))
WORLDS = ('A', 'B', 'single_plus', 'single_minus', 'both', 'static',
          'empty', 'contact', 'blind_A', 'blind_B')
_X = (-1.05, -.90, -.75, -.60, -.45, -.30, -.15, 0., 0., 0., 0., 0., 0.)
_YAW = (0., 0., 0., 0., 30., 60., 90., 120., 150., 150., 150., 150., 150.)
_TRACKS = ((.45, 1), (.45, -1), (.90, 1), (.90, -1))
_ENTER = {'A': (0, 3), 'B': (1, 2), 'single_plus': (0,), 'single_minus': (1,),
          'both': (0, 1, 2, 3), 'static': ()}


def paths():
    return {name: np.array([[0., 0., 1.], [.45, sign*.30, 1.],
                            [.90, sign*.30, 1.], [1.35, 0., 1.]])
            for name, sign in [('plus', 1), ('minus', -1)]}


def _distance(tick, speed, enters, blind):
    """Absolute Y for an axis-aligned cart. Linear travel then 0.2 s constant braking."""
    if not enters and not blind:
        return .75
    # Both blind outcomes share positions up to and including tick 8.
    brake_tick = 11 if enters else 8
    if tick <= brake_tick:
        return .30 + (2.30 - tick/5)*speed
    return .30 if enters else .30 + .60*speed


def generate(seed, world):
    if world not in WORLDS:
        raise ValueError(world)
    rng = np.random.default_rng(seed)
    y0 = rng.uniform(-.03, .03)
    bias = rng.uniform(-2., 2.)
    speed = rng.uniform(.48, .52)
    heights = rng.uniform(1.15, 1.35, 4).tolist()
    poses, solids = [], []
    blind = world.startswith('blind_')
    for tick, (x, yaw) in enumerate(zip(_X, _YAW)):
        scale = max(0., 1.-tick/7)
        poses.append([x, scale*y0, yaw + scale*bias])
        front = 1.55 if world == 'contact' else 1.80
        boxes = [[front, -.65, 0., front+.10, .65, 1.90]]
        if world not in ('empty', 'contact'):
            moving = _ENTER[world.removeprefix('blind_')]
            for i, (track, side) in enumerate(_TRACKS):
                y = side*_distance(tick, speed, i in moving, blind)
                boxes.append([track-.06, y-.06, 0., track+.06, y+.06, heights[i]])
        solids.append(boxes)
    return dict(seed=int(seed), world=world, poses=poses, pitch=[0.]*13, solids=solids)


def render(meta):
    """Kinematic DIRECT replay, E2.15 optical conventions. No physics metadata returned."""
    import pybullet as pb
    from wms.camera import capture

    if any(len(meta[field]) != 13 for field in ('poses', 'pitch', 'solids')):
        raise ValueError('expected 13 frames')
    client = pb.connect(pb.DIRECT)
    if client < 0:
        raise RuntimeError('PyBullet DIRECT connection failed')
    frames = []
    try:
        for box in _ROOM:
            _add_box(pb, client, box)
        bodies = [_add_box(pb, client, b) for b in meta['solids'][0]]
        for (x, y, yaw), pitch, boxes in zip(meta['poses'], meta['pitch'], meta['solids']):
            if len(boxes) != len(bodies):
                raise ValueError('unexpected object count')
            for uid, b in zip(bodies, boxes):
                center = (np.asarray(b[:3])+b[3:])/2
                pb.resetBasePositionAndOrientation(uid, center.tolist(), [0., 0., 0., 1.],
                                                  physicsClientId=client)
            a = np.deg2rad(yaw)
            eye = [x, y, 1.]
            target = [x+np.cos(a), y+np.sin(a), 1.+np.tan(np.deg2rad(pitch))]
            raw = capture(client, eye, target, **_SENSOR)
            frame = {k: raw[k] for k in ('rgb', 'valid', 'depth', 'K', 'camera_to_world')}
            frame['K'][:2, 2] = (40., 29.)
            frame['camera_to_world'][:3, 3] = eye
            frames.append(frame)
    finally:
        pb.disconnect(physicsClientId=client)
    return frames


def _checked_gap(path, boxes):
    exact = _clearance(path, boxes)
    sampled = _sample_gap(path, boxes)
    if not -1e-12 <= sampled-exact <= .000126:
        raise ValueError(('clearance mismatch', exact, sampled))
    return exact


def truth(meta, paths):
    """Candidates start after all braking. Audit the entire executed motion separately."""
    solids = np.asarray(meta['solids'], dtype=float)
    eye = np.array([[x, y, 1.] for x, y, _ in meta['poses']])
    if (eye.shape != (13, 3) or solids.ndim != 3 or solids.shape[0] != 13 or
            solids.shape[2] != 6 or not np.isfinite(solids).all() or
            np.any(solids[:, :, 3:] <= solids[:, :, :3])):
        raise ValueError('invalid history')
    # Each cart moves monotonically along Y through its braking interval. The union
    # AABB over the prefix contains the whole moving solid at every physical instant.
    # Checking this stronger static condition is sufficient for a clear execution.
    envelope = np.concatenate((solids[:, :, :3].min(axis=0), solids[:, :, 3:].max(axis=0)), axis=1)
    if _checked_gap(eye, (*_ROOM, *envelope)) <= .001:
        raise ValueError('executed motion not clear of the swept solids')
    if any(not np.array_equal(path[0], eye[-1]) for path in paths.values()):
        raise ValueError('candidate origin')
    final = (*_ROOM, *solids[-1])
    return {cid: _checked_gap(path, final) for cid, path in paths.items()}

"""E2.08 controlled RGB-D prefixes and evaluator-only analytic ground truth.

Metres, +z up, yaw in degrees from +x towards +y (left). Scripted kinematics
at 5 Hz, ideal poses, no noise or dynamics prediction. The room is closed.
A seed shares the approach, turn sign, obstacle dimensions and initial scene
across the five return/change scripts. The dogleg is mirrored independently.
Low and overhead rails miss the optical centre row. Their front x is set by
the *fixed* 0.75 m probe to include contact and a nearby grazing probe.
These layouts test specific mechanisms, not natural behaviour frequencies.

Queries freeze the current solids over each hypothetical action. Moves are
piecewise linear between exposures. Removal and replacement occur immediately
before the marked exposure. No label, change schedule, box or scene identifier
is supplied in a frame or used in specifying a candidate.
"""
import math

import numpy as np


_NAMES = ("low", "overhead", "dogleg", "return", "relocate", "replace", "remove", "blind")
_SENSOR = dict(width=80, height=60, fov=78., near=.05, far=10.)
# Each row is xmin, ymin, zmin, xmax, ymax, zmax. Floor and ceiling are solids.
_ROOM = (
    (-4., -3., -.1, 4., 3., 0.), (-4., -3., 2.6, 4., 3., 2.7),
    (-4., -3., 0., -3.9, 3., 2.6), (3.9, -3., 0., 4., 3., 2.6),
    (-4., -3., 0., 4., -2.9, 2.6), (-4., 2.9, 0., 4., 3., 2.6),
)
# Local displacements in world axes. Commands are independent of all solids.
_ROUTES = {
    "step": ((.36, 0.),),
    "line_a": ((.75, 0.),),
    "line_b": ((.758, 0.),),
    "line_c": ((1.18, 0.),),
    "left": ((.25, .34), (.53, .56), (1.13, .56)),
    "right": ((.25, -.34), (.53, -.56), (1.13, -.56)),
    "back": ((-.36, 0.),),
}


def cases(seed):
    """All layouts use the same prespecified strata, without seed filtering."""
    return list(_NAMES)


def _clearance(path, boxes):
    """Exact minimum signed translation distance to any one solid, float64.

    Minkowski-add the capsule's vertical segment to the box, then subtract
    radius from its signed distance. In the interior this distance is the
    upper envelope of six affine plane offsets, minimized at an endpoint or
    a plane crossing. Outside, z is constant. Each quadratic piece is flat,
    minimized at a projected XY corner, or minimized at a face transition.
    For an edge/face with just one varying exterior offset its zero crossing
    is also included. This covers zero-length segments and deep penetration.
    """
    path = np.asarray(path, dtype=np.float64)
    boxes = np.asarray(boxes, dtype=np.float64)
    if (path.ndim != 2 or path.shape[1] != 3 or len(path) < 2
            or not np.isfinite(path).all() or np.any(path[:, 2] != path[0, 2])):
        raise ValueError("expected a finite horizontal polyline")
    lo = boxes[:, :3] - [0., 0., .30]
    hi = boxes[:, 3:] + [0., 0., .30]
    start = path[:-1, None, :]
    velocity = np.diff(path, axis=0)[:, None, :]
    planes = np.concatenate((lo - start, start - hi), axis=2)
    rates = np.concatenate((-velocity, velocity), axis=2)

    def ratio(numerator, denominator):
        return np.divide(numerator, denominator, out=np.zeros_like(numerator),
                         where=denominator != 0.)

    i, j = np.triu_indices(6, k=1)
    crossing = ratio(planes[..., j] - planes[..., i], rates[..., i] - rates[..., j])
    boundary = ratio(-planes, rates)
    corners = boxes[:, [[0, 1], [0, 4], [3, 1], [3, 4]]]
    vxy = velocity[:, :, None, :2]
    projection = ratio(((corners - start[:, :, None, :2]) * vxy).sum(-1),
                       (vxy * vxy).sum(-1))
    end = np.ones_like(projection[..., :1])
    t = np.concatenate((0. * end, end, crossing, boundary, projection), axis=2)
    p = start[:, :, None, :] + np.clip(t, 0., 1.)[..., None] * velocity[:, :, None, :]
    d = np.maximum(lo[:, None, :] - p, p - hi[:, None, :])
    distance = np.linalg.norm(np.maximum(d, 0.), axis=-1) + np.minimum(d.max(-1), 0.)
    return float(distance.min() - .20)


def _layout(seed, name):
    """Ranges below are continuous uniforms, with independent fair signs."""
    rng = np.random.default_rng(seed)
    turn = int(rng.choice([-1, 1]))
    side = int(rng.choice([-1, 1]))
    y0 = rng.uniform(-.14, .14)
    x = rng.uniform(.83, .98)
    y = rng.uniform(-.055, .055)
    half = rng.uniform(.13, .21)
    thick = rng.uniform(.10, .23)
    top = rng.uniform(1.51, 2.04)
    box = (x, y - half, 0., x + thick, y + half, top)
    if name in ("low", "overhead"):
        dz = rng.uniform(.035, .135)
        front = .75 + math.sqrt(.20**2 - dz**2)
        bottom, top = (0., .70 - dz) if name == "low" else (1.30 + dz, 2.6)
        box = (front, y - half, bottom, front + thick, y + half, top)
    if name == "dogleg":
        # A screen shadows part of the near jamb on approach. The side step
        # reaches the opening at y = +/- .52 before advancing between jambs.
        edge = rng.uniform(.12, .21)
        outer = rng.uniform(.84, 1.01)
        screen = rng.uniform(.34, .41)

        def slab(a, b, c, d):
            left, right = sorted((side * c, side * d))
            return (a, left, 0., b, right, 2.1)

        solids = [slab(x, x + thick, -1.25, edge),
                  slab(x, x + thick, outer, 1.42),
                  slab(screen, screen + .08, -.30, -.065)]
    else:
        solids = [box]
    return turn, side, y0, solids


def _script(name, turn, side, y0, solids):
    poses = []
    checks, visits, changes = [], [], {}
    tags = [name, "approach", "offscreen", "redirect"]

    def pose(x, y, angle):
        poses.append((x, y, turn * angle))

    def check():
        checks.append(len(poses) - 1)

    def rotate(angles):
        x, y, _ = poses[-1]
        for a in angles:
            pose(x, y, a)

    for k in range(6):
        pose((k - 5) / 5, y0 * (5 - k) / 5, 0)
    check()
    rotate(range(30, 181, 30))
    check()
    if name in ("low", "overhead"):
        tags.extend(["off_row", "short_backstep"])
        pose(-.20, 0., 180)
        pose(0., 0., 180)
        check()
    elif name == "dogleg":
        tags.extend(["offset_door", "partial_occlusion", "detour"])
        for k in range(1, 7):
            pose(0., side * .52 * min(k, 3) / 3, 180 - 30 * k)
        for k in range(1, 5):
            pose(.25 * k, side * .52, 0)
            if k == 2:
                check()
    elif name == "remove":
        tags.extend(["dynamic", "in_range"])
        changes[len(poses)] = []
        rotate(range(150, -1, -30))
        check()
        rotate(range(30, 181, 30))
        check()
    else:
        tags.extend(["revisit", "out_of_range"])
        if name == "return":
            tags.append("multiple_exits")
        if name in ("relocate", "replace"):
            tags.append("dynamic")
        for _ in range(2 if name == "return" else 1):
            steps = 9 if name == "blind" else 6
            for k in range(1, steps + 1):
                pose(-.30 * k, 0., 180)
            # Matched pause while facing away, with or without a change.
            x1, y1, _, x2, y2, top = solids[0]
            for k in range(1, 4):
                if name == "relocate":
                    shift = side * .20 * k
                    changes[len(poses)] = [(x1, y1 + shift, 0., x2, y2 + shift, top)]
                elif name == "replace" and k == 2:
                    centre = -side * .57
                    changes[len(poses)] = [(x1, centre - .18, 0., x2, centre + .18, .64)]
                pose(-.30 * steps, 0., 180)
            for k in reversed(range(steps)):
                if k == 4:
                    # First return of the original front into the 2.25 m ball.
                    visits.append(len(poses))
                # 100 degrees keeps even the displaced box out of the
                # horizontal field of view until the final turn to inspect it.
                yaw = 180 if name == "blind" else max(100, 180 - 30 * (steps - k))
                pose(-.30 * k, 0., yaw)
            check()
            if name != "blind":
                rotate((75, 50, 25, 0))
                check()
                rotate(range(30, 181, 30))
                check()
    return poses, checks, visits, changes, tags


def _commands(eye, ids):
    result = {}
    for cid in ids:
        delta = _ROUTES[cid]
        path = np.tile(eye, (len(delta) + 1, 1))
        path[1:, :2] += delta
        path.setflags(write=False)
        result[cid] = path
    return result


def _add_box(p, client, box):
    lo, hi = np.asarray(box).reshape(2, 3)
    half = ((hi - lo) / 2).tolist()
    shape = p.createCollisionShape(p.GEOM_BOX, halfExtents=half, physicsClientId=client)
    visual = p.createVisualShape(p.GEOM_BOX, halfExtents=half, rgbaColor=[.61, .65, .70, 1.],
                                 physicsClientId=client)
    return p.createMultiBody(0, shape, visual, ((lo + hi) / 2).tolist(), physicsClientId=client)


def _render(poses, solids, changes):
    import pybullet as p
    from wms.camera import capture

    client = p.connect(p.DIRECT)
    if client < 0:
        raise RuntimeError("PyBullet DIRECT connection failed")
    frames = []
    try:
        for box in _ROOM:
            _add_box(p, client, box)
        ids = [_add_box(p, client, b) for b in solids]
        for tick, (x, y, yaw) in enumerate(poses):
            if tick in changes:
                for body in ids:
                    p.removeBody(body, physicsClientId=client)
                ids = [_add_box(p, client, b) for b in changes[tick]]
            a = math.radians(yaw)
            eye = [x, y, 1.]
            target = [x + math.cos(a), y + math.sin(a), 1.]
            raw = capture(client, eye, target, **_SENSOR)
            frame = {k: raw[k] for k in ("rgb", "valid", "depth", "K", "camera_to_world")}
            # TinyRenderer flips v after rasterization. Keep exact commanded
            # translations instead of the float32 inverse view's roundoff.
            h, w = frame["depth"].shape
            frame["K"][:2, 2] = (w / 2., h / 2. - 1.)
            frame["camera_to_world"][:3, 3] = eye
            frames.append(frame)
    finally:
        p.disconnect(physicsClientId=client)
    return frames


def _evaluate(poses, queries, solids, changes, name):
    labels, prefix = {}, []
    for tick, (x, y, _) in enumerate(poses):
        centre = np.array([x, y, 1.])
        previous = centre if not tick else np.array([*poses[tick - 1][:2], 1.])
        segment = [previous, centre]
        prefix.append(_clearance(segment, _ROOM))
        if tick in changes and name == "relocate":
            # Relative motion in the old box frame over the whole interval.
            shift = np.subtract(changes[tick][0][:3], solids[0][:3])
            prefix.append(_clearance([previous, centre - shift], solids))
        elif solids:
            prefix.append(_clearance(segment, solids))
        if tick in changes:
            solids = changes[tick]
            if solids:
                prefix.append(_clearance([centre, centre], solids))
        if tick in queries:
            labels[str(tick)] = {cid: _clearance(path, [*_ROOM, *solids])
                                 for cid, path in queries[tick].items()}
    if not np.isfinite(prefix).all() or min(prefix) <= 0.:
        raise ValueError("invalid or colliding executed prefix")
    return labels, min(prefix)


def generate(seed, name):
    """Return measured frames, current hints, read-only probes and offline metadata."""
    if name not in _NAMES:
        raise ValueError(name)
    turn, side, y0, solids = _layout(seed, name)
    poses, checks, visits, changes, tags = _script(name, turn, side, y0, solids)
    frames = _render(poses, solids, changes)
    offers, queries = [], {}
    for tick, frame in enumerate(frames):
        eye = frame["camera_to_world"][:3, 3]
        # An intentional directional hint early on, revised when turning.
        # At a decision all candidates are available to the writer together.
        direction = "left" if turn == 1 else "right"
        hints = (direction,) if tick < 5 else ("line_c", "back")
        offers.append(_commands(eye, _ROUTES if tick in checks else hints))
        if tick in checks:
            queries[tick] = _commands(eye, _ROUTES)
    labels, prefix_min = _evaluate(poses, queries, solids, changes, name)
    metadata = dict(stratum="stress" if name == "blind" else "normal",
                    labels=labels, prefix_min=prefix_min, tags=tags,
                    revisit=visits[0] if visits else None, revisits=visits,
                    seed=int(seed), name=name, poses_xy_yaw_deg=poses,
                    room=_ROOM, initial_boxes=solids, changes={str(k): v for k, v in changes.items()},
                    sensor=dict(_SENSOR), frequency_hz=5, reference="box_sdf_exact_float64")
    return frames, offers, queries, metadata

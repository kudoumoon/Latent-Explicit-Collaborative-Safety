"""H2. Per-ray evidence from one F3 ticket and the public plan plane."""
import numpy as np

from experiments.E4_68F_relations import relook as f


def _half_distances(points, relative):
    """Minimize centre distance on [0,.5] and [.5,1] along relative motion."""
    denom = np.sum(relative**2, axis=-1)
    dot = np.sum(relative * points, axis=-1)
    t = np.divide(dot, denom, out=np.zeros_like(dot), where=denom > 0)
    return np.stack([
        np.linalg.norm(points - np.clip(t, start, start + .5)[..., None] * relative, axis=-1)
        for start in (0., .5)
    ], axis=1)


def measure(tile, rays, actions):
    """Use F.review inputs, including the centre and frame order 36, 42, 48.

    Results index candidate, half-second, frame, row and column. The two
    halves may share an observation. OR over halves before counting pixels.
    Gap is a static projected margin in metres, infinite for zero depth.
    A verified old vacancy only concerns that old static point at departure.
    """
    for name, value, shape in (('tile', tile, (3, 12, 12)), ('rays', rays, (12, 12, 2)),
                               ('actions', actions, (34, 2))):
        f.check(isinstance(value, np.ndarray) and value.shape == shape
                and value.dtype.kind == 'f' and np.isfinite(value).all(), name)
    f.check((tile >= 0).all(), 'negative depth')
    tile, rays, actions = (x.astype(float, copy=False) for x in (tile, rays, actions))
    points = tile[..., None] * rays
    gap = _half_distances(points, actions[:, None, None, None, :]) - (f.RADIUS - .001)
    gap[:, :, tile == 0] = np.inf
    conflict = gap < 0

    # A border pixel has no complete neighbourhood inside the purchased tile.
    # Missing checks apply to old conflicts only. Nearby occlusion is not a pass.
    cleared = np.zeros_like(conflict)
    unknown = np.zeros_like(conflict)
    for frame in (0, 1):
        response = f.response(tile[frame], tile[2])
        prior = conflict[:, :, frame]
        inner = prior[:, :, 1:-1, 1:-1]
        cleared[:, :, frame, 1:-1, 1:-1] = inner & response['passed']
        unknown[:, :, frame] = prior
        unknown[:, :, frame, 1:-1, 1:-1] = inner & response['missing']

    # Fixed-ray axial change over half a second, without identity tracking.
    velocity = 2. * (tile[2] - tile[0])[..., None] * rays
    distance = _half_distances(points[2], actions[:, None, None, :] - velocity)
    moving = np.zeros_like(conflict)
    moving[:, :, 2] = (tile[0] > 0) & (tile[2] > 0) & (distance < f.RADIUS - .001)
    return dict(conflict=conflict, cleared=cleared, unknown=unknown,
                moving=moving, gap=gap.astype(np.float32))

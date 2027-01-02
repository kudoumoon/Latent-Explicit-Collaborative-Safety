"""A motion query measures the time evolution of the nearest observed surface.
Only depth, intrinsics, sensor poses, gravity and a single motion enter this API.
"""
import numpy as np
from scipy.spatial import cKDTree
from .core import require

FRAMES = np.array([0, 12, 24, 30, 36, 39, 42, 45, 48])
MODES = ('action', 'last', 'bag', 'directed')


def basis(up):
    require(up.shape == (3,) and abs(np.linalg.norm(up)-1.) < 1e-5, 'unit up')
    forward = np.cross(up, [1., 0., 0.])
    require(np.linalg.norm(forward) > 1e-6, 'gravity parallel to image x')
    forward /= np.linalg.norm(forward)
    return np.stack((np.cross(forward, up), forward, up), axis=1)


class Profile:
    """Cache the sensor-only part. No path is ever written to the cache."""
    def __init__(self, z, k, pose, up, times, frames=FRAMES):
        self.b = basis(up)
        self.standard = np.array_equal(frames, FRAMES)
        self.age = times[-1]-times[frames]
        require(z.shape in ((49, 30, 52), (49, 60, 104)) and
                np.isfinite(z).all() and np.all(z >= 0) and
                pose.shape == (49, 4, 4) and np.allclose(pose[-1], np.eye(4), atol=1e-5)
                and np.allclose(times, np.arange(49)/24., atol=1e-6, rtol=0), 'pose or samples')
        # Shared 12-pixel lattice for Diverse. P0 uses its native 6-pixel lattice.
        step = 360//z.shape[1]
        v, u = np.indices(z.shape[1:]).reshape(2, -1)*step+step//2
        dirs = np.stack((u, v, np.ones_like(u)), -1) @ np.linalg.inv(k).T
        self.trees = []
        for t in frames:
            depth = z[t].ravel()
            good = depth > 0
            p = dirs[good]*depth[good, None]
            require(len(p) >= 4, 'insufficient valid depth')
            p = (p@pose[t, :3, :3].T+pose[t, :3, 3])@self.b
            # A point-to-capsule query becomes a ball query in this space.
            p[:, 2] = np.maximum(0., abs(p[:, 2])-.30)
            self.trees.append(cKDTree(p))

    def read(self, path, clock):
        require(self.standard, "read requires default samples")
        require(path.shape == (13, 3) and np.linalg.norm(path[0]) < 1e-5 and
                np.isfinite(path).all() and np.max(abs(path@self.b[:, 2])) < 1e-5
                and clock.shape == (13,) and clock[0] == 0. and np.all(np.diff(clock) > 0),
                'invalid request')
        q = path@self.b
        q[:, 2] = 0.
        dist = np.stack([t.query(q, k=[1, 4])[0] for t in self.trees])-.20
        step = np.linalg.norm(np.diff(q, axis=0), axis=1)
        move = np.r_[q[-1, :2], step.sum(), step/np.diff(clock), clock[-1]]
        last = dist[-1]
        # Symmetric statistics of the entire history at the same world probe.
        bag = np.concatenate([f(dist, axis=0) for f in (np.min, np.max, np.mean, np.std)], 1)
        # Backward differences extrapolate a *distance field*, not material velocity.
        slope = (last-dist[-4:-1])/self.age[-4:-1, None, None]
        trend = np.median(slope, axis=0)
        projected = last+clock[:, None]*trend
        temporal = np.c_[trend, np.ptp(slope, axis=0), projected,
                         last-dist[0], last-dist[2]]
        return move, last, bag, temporal


def pool(x):
    return np.concatenate([f(x, axis=0) for f in (np.min, np.mean, np.max)] +
                          [x[t] for t in (0, 4, 8, 12)])


def features(parts, mode):
    move, last, bag, temporal = parts
    require(mode in MODES, 'mode')
    blocks = [move, pool(last), pool(bag), pool(temporal)]
    return np.concatenate(blocks[:MODES.index(mode)+1])

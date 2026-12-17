"""Address a sampled ray on the HY input lattice, without inferring receptive fields."""
import numpy as np


def address(tick, pixel):
    t, p = np.broadcast_arrays(tick, pixel)
    if (t.dtype.kind not in 'iu' or p.dtype.kind not in 'iu'
            or np.any((t < 0) | (t > 12) | (p < 0) | (p >= 4800))):
        raise ValueError("invalid 13-frame observation or 80x60 ray")
    t, p = t.astype(np.int64), p.astype(np.int64)
    v, u = np.divmod(p, 80)
    return np.stack(((t + 3)//4, (2*v+1)*30//120, (2*u+1)*52//160), -1)


def check_rays(state, frames):
    """Check pose and intrinsics via independent world-to-sensor reprojection."""
    s = state.surface
    grid = address(s['t'], s['pixel'])
    errors = []
    for i in np.unique(s['t']):
        rows = s['t'] == i
        obs = frames[int(i)]
        pose = obs.camera_to_world
        x, y, z = ((s['p'][rows] - pose[:3, 3]) @ pose[:3, :3]).T
        v, u = np.divmod(s['pixel'][rows], 80)
        if obs.tick != i or np.any(z >= 0):
            raise ValueError('source time/depth')
        predicted = np.stack((obs.K[0, 2] - obs.K[0, 0]*x/z,
                              obs.K[1, 2] + obs.K[1, 1]*y/z, -z))
        errors.append(np.max(np.abs(predicted - np.stack((u, v, obs.depth[v, u])))))
    if errors and not max(errors) < 1e-9:
        raise ValueError('source reprojection')
    return grid, float(max(errors)) if errors else None

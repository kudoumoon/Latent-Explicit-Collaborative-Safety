"""M3. Per-history inputs from the public centre grid and proposed actions only."""
import numpy as np
import torch

from experiments.E4_68F_relations import closest, learn as f, relook as ray
from experiments.E4_68H_relations.interval import _half_distances
from experiments.E4_68J_evidence.relation import references


FIELDS = ('z', 'valid', 'pose', 'k', 'action')
RATE_FRAMES = (24, 36, 44, 47)  # F.geometry channels 8:16, in (rate, valid) pairs.
F3_COUNT = 39


def _same_view(pose, frames):
    # One intrinsic matrix per history. Compare poses in their original precision.
    return (pose[:, frames] == pose[:, -1:]).all(axis=(-1, -2))


def motion_mask(data):
    """[history, patch] rays eligible for the two H5 windows, even if votes vanish."""
    fixed = _same_view(data['pose'], ray.FRAMES).all(1)
    valid = data['valid'][:, ray.FRAMES].all(1)
    return fixed[:, None] & valid.reshape(len(fixed), ray.PATCHES)


def _validate(x):
    z, valid, pose, k, action = (x[key] for key in FIELDS)
    n = len(z)
    f.check(n > 0 and z.shape == valid.shape == (n, 49, 30, 52)
            and pose.shape == (n, 49, 4, 4) and k.shape == (n, 3, 3)
            and action.shape == (n, 34, 3), 'public shapes')
    f.check(all(np.isfinite(v).all() for v in (z, pose, k, action)), 'nonfinite public input')
    f.check(valid.dtype == np.bool_ and (z >= 0).all() and np.array_equal(z > 0, valid)
            and valid[:, -1].any(axis=(1, 2)).all(), 'invalid or missing current depth')
    f.check((k[:, (0, 1), (0, 1)] > 0).all() and np.allclose(k[:, 2], [0, 0, 1])
            and np.allclose(k[:, (0, 1), (1, 0)], 0), 'camera intrinsics')
    rot = pose[:, :, :3, :3].astype(float)
    f.check(np.allclose(pose[:, :, 3], [0, 0, 0, 1], atol=1.e-5)
            and np.allclose(pose[:, -1], np.eye(4), atol=1.e-5)
            and np.allclose(rot.swapaxes(-1, -2) @ rot, np.eye(3), atol=1.e-5)
            and np.allclose(np.linalg.det(rot), 1., atol=1.e-5), 'camera pose')


def _support(depth, unit, path):
    """J's signed H5 support before pooling. Only defined for fixed camera rays."""
    points = depth[-1, :, None] * unit

    def kernel(relative):
        return np.exp(-.5 * (_half_distances(points, relative) / ray.RADIUS)**2)

    base = kernel(path[:, None])
    rates = 4. * np.diff(depth, axis=0)[..., None] * unit
    first, second = (kernel(path[:, None] - rate) - base for rate in rates)
    votes = np.stack([np.maximum(0., np.minimum(s*first, s*second))
                      for s in (1., -1.)], axis=2)
    return votes.reshape(len(path), 4, -1)


def _priors(x, device):
    """F's planar and J's 3D distances. Neither requires common last views."""
    y, u = np.divmod(np.arange(ray.PATCHES), 52)
    mask = motion_mask(x)
    n, a = x['action'].shape[:2]
    g, sphere = np.empty((2, n, a), np.float32)
    # Zero is no signed support. motion_mask distinguishes unmeasured rays
    # from measured ones with no change or disagreeing window signs.
    motion = np.zeros((n, a, 4, ray.PATCHES), np.float32)
    for i, actions in enumerate(x['action']):
        depth = x['z'][i, ray.FRAMES].reshape(3, -1)
        valid = depth[-1] > 0
        basis = ray.motion_basis(actions)
        path = actions @ basis
        vec = ray.rays(12*u+6, 12*y+6, x['k'][i], np.eye(3))
        unit = vec @ basis
        planar = depth[-1, valid, None] * unit[valid]
        spatial = depth[-1, valid, None] * vec[valid]
        g[i] = (.199 - ray.swept_distance(planar, path).min(1)) / ray.RADIUS
        near = ray.swept_distance(spatial, actions).min(1)
        sphere[i] = ((.199 - near) / ray.RADIUS).clip(-8, 1)
        keep = mask[i]
        if keep.any():
            motion[i][..., keep] = _support(depth[:, keep], unit[keep], path)
    return tuple(torch.as_tensor(v, device=device) for v in (g, sphere, motion))


def public_geometry(data, device):
    """Return obs, command, bias, arrival, g, sphere, motion in M2 order."""
    x = {key: data[key] for key in FIELDS}
    _validate(x)
    # Keep F's batch size for the SVD and projections when replaying its prefix.
    chunks = []
    for start in range(0, len(x['z']), F3_COUNT):
        batch = {key: v[start:start+F3_COUNT] for key, v in x.items()}
        obs, command, bias, arrival = f.geometry(*f.arrays(batch, device))
        # Preserve every pose-transformed point and F's raw cross-view contrast
        # (channel 5). Only the rate and its validity require identical rays.
        fixed = torch.as_tensor(_same_view(batch['pose'], RATE_FRAMES), device=device)
        obs[..., 8:].unflatten(-1, (4, 2)).masked_fill_(~fixed[:, None, None, :, None], 0.)
        chunks.append((obs, command, bias, arrival))
    common = tuple(torch.cat(parts) for parts in zip(*chunks)) if len(chunks) > 1 else chunks[0]
    result = (*common, *_priors(x, device))
    f.check(all(torch.isfinite(v).all() for v in result), 'nonfinite geometry')
    return result


def verify_f3(data, features):
    """Replay all seven tensors with the frozen F and J implementations."""
    x = {key: data[key][:F3_COUNT] for key in FIELDS}
    f.check(len(x['z']) == F3_COUNT, 'F3 prefix')
    device = features[0].device
    g = closest.geometry(x['z'], x['valid'], x['k'], x['action'])
    original = (*f.geometry(*f.arrays(x, device)), torch.as_tensor(g, device=device,
                 dtype=torch.float32), *references(x, device))
    keys = ('obs', 'command', 'bias', 'arrival', 'g', 'sphere', 'motion')
    for name, old, new in zip(keys, original, features, strict=True):
        f.check(old.dtype == new.dtype and torch.equal(old, new[:F3_COUNT]), 'F3 replay ' + name)
    return True

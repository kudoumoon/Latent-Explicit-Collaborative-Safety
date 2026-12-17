"""Pinned 16 Hz camera records, chronological windows and separate reference assets."""
import json
from pathlib import Path
import re

import numpy as np

from .acquire import FILES, check, digest, inputs


def verify(path, sha):
    check(path.is_file() and not path.is_symlink() and digest(path.read_bytes()) == sha, path.name)


def camera(root, episode, scene, hashes):
    key = 'train/episodes/'+episode
    folder = root/key
    for suffix in FILES:
        name = key+'/'+suffix
        verify(root/name, hashes[name])
    meta = json.loads((folder/'meta.json').read_text())
    fmt = json.loads((folder/'render/render.json').read_text())
    check(meta['split'] == 'train' and meta['scene'] == scene and meta['id'] == episode
          and meta['kind'] == 'train_episode' and re.fullmatch('[A-Za-z0-9_]+', meta['region']),
          'training identity')
    check(fmt['fps'] == 16 and fmt['resolution'] == [1280, 720] and meta['kinematics_hz'] == 48,
          'camera format')

    def get(name):
        data = np.load(folder/'render'/(name+'.npy'), allow_pickle=False)
        check(np.isfinite(data).all(), 'nonfinite '+name)
        return data.astype(float)

    t, poses, intr = map(get, ('timestamps', 'poses', 'intrinsics_native'))
    n = len(t)
    check(n == meta['n_frames16'] and n >= 52 and poses.shape == (n, 4, 4)
          and intr.shape == (n, 4) and np.all(intr[:, :2] > 0), 'shape')
    check(np.allclose(t, np.arange(n)/16, rtol=0., atol=1e-6), 'clock')
    with np.load(folder/'trajectory.npz', allow_pickle=False) as traj:
        check(len(traj['t']) == (n-1)*3+1 and np.allclose(traj['t'][::3], t, rtol=0., atol=1e-6),
              '48 Hz synchronization')
        xy = traj['xy'][::3].astype(float)
        yaw = np.deg2rad(traj['yaw'][::3].astype(float))
        ground = traj['ground'][::3].astype(float)
    r = poses[:, :3, :3]
    check(np.all(poses[:, 3] == [0., 0., 0., 1.]) and np.all(np.linalg.det(r) > 0.)
          and np.allclose(r.transpose(0, 2, 1) @ r, np.eye(3), rtol=0., atol=1e-5), 'rigid')
    dxy = np.max(abs(poses[:, :2, 3]*[1., -1.]-xy))
    forward = poses[:, :2, 2]*[1., -1.]
    forward /= np.linalg.norm(forward, axis=1, keepdims=True)
    dyaw = np.max(abs(forward-np.stack([np.cos(yaw), np.sin(yaw)], 1)))
    dz = np.max(abs(poses[:, 2, 3]-ground-meta['eye_m']))
    info = dict(episode=episode, scene=scene, region=meta['region'], samples=n,
                max_xy_m=float(dxy), max_forward_error=float(dyaw), max_nominal_z_m=float(dz),
                constant_height=bool(np.ptp(poses[:, 2, 3]) == 0))
    check(dxy <= .001 and dyaw <= .001 and np.isfinite(dz), ('alignment', info))
    focal = intr[:, :2]/16
    center = intr[:, 2:]/16+[-.5, 7.]
    k = np.broadcast_to(np.eye(3), (n, 3, 3)).copy()
    k[:, 0, 0], k[:, 1, 1] = focal.T
    k[:, :2, 2] = center
    return info, poses, k, t


def regions(root, scene, region, hashes):
    name = f'scenes/{scene}/geometry/{region}.npz'
    verify(root/name, hashes[name])
    with np.load(root/name, allow_pickle=False) as archive:
        occ = np.unpackbits(archive['occ'], axis=2)[:, :, :int(archive['occ_shape'][2])].astype(bool)
        check(occ.shape == tuple(archive['occ_shape']), 'grid dimensions')
        origin = archive['region'][:3].astype(float)
        voxel = float(archive['voxel'].item())
        check(abs(voxel-.05) < 1e-8 and np.isfinite(origin).all(), 'grid metric')
    return occ, origin, voxel


def windows(n):
    check(n >= 52, 'short recording')
    return [np.arange(i-48, i+1, 4) for i in np.rint(np.linspace(48, n-1, 4)).astype(int)]


if __name__ == '__main__':
    import sys
    root = Path(sys.argv[1])
    episodes, hashes = inputs(root/'manifest')
    for name, ep in episodes.items():
        info = camera(root, ep, name, hashes)[0]
        print(json.dumps(info, allow_nan=False), flush=True)

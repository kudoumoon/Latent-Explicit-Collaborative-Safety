"""Isolate F3 training views from the scorer. No oracle addresses in the input bank."""
import json
import sys
from pathlib import Path

import numpy as np

from experiments.E4_52_history_binding.protocol import check, digest, sha, store
from experiments.E4_67C9_motion.capture import calibration

PIN = 'a02d239cd309140d9d1120d7196e18537b7b3547a11836c84b34219b0789171c'
ORDER = '8ed2ffef422b99c2bc444781fa64a89512279e07f64c64bed3dc87149d6f23bf'


def isolate(root, out):
    check(sha(root/'SHA256SUMS') == PIN, 'edition')
    samples = sorted(root.glob('Sample_*'))
    check(len(samples) == 13, 'sample count')
    parents, keys, roster, physical = set(), [], {}, []
    for sample in samples:
        rows = json.loads((sample/'metadata/lineage.json').read_bytes())['histories']
        check(len(rows) == 3 and len({r['parent_key'] for r in rows}) == 1, 'family')
        parents.add(rows[0]['parent_key'])
        actions = np.load(sample/'actions/candidates.npy')
        trajectory = np.load(sample/'actions/trajectories.npy')
        check(actions.shape == (34, 3) and trajectory.shape == (34, 13, 4, 4)
              and np.allclose(trajectory[:, :, :3, 3], actions[:, None]*np.linspace(0, 1, 13)[None, :, None]),
              'trajectory')
        for row in rows:
            i = f'{len(keys):03d}'
            check(row['split'] == 'train' and row['query_frame'] == 48, 'sealed split')
            keys.append(row['history_key'])
            obs = sample/row['observation_path']
            c = json.loads((obs/'calibration.json').read_bytes())
            k, camera, t = (np.asarray(c[j]) for j in ('K_rgb', 'camera_cv', 't_s'))
            calibration(k, camera, t)
            rgb = np.load(obs/'rgb/frames.npy', mmap_mode='r')
            check(rgb.shape == (49, 360, 624, 3) and rgb.dtype == np.uint8, 'rgb')
            path = out/(i+'.npz')
            with path.open('xb') as f:
                np.savez(f, rgb=rgb, camera_cv=camera, K_rgb=k, t_s=t)
            roster[i] = sha(path)
            z, valid = [np.load(obs/j/'frames.npy', mmap_mode='r')[:, 6::12, 6::12].copy()
                        for j in ('depth', 'valid_mask')]
            check(z.shape == valid.shape == (49, 30, 52) and valid.dtype == np.bool_
                  and np.isfinite(z[valid]).all() and (z[valid] > 0).all(), 'centre depth')
            physical.append((np.where(valid, z, 0), valid, camera, k, actions, rgb[:, 6::12, 6::12].copy()))
    check(len(parents) == 13 and digest(chr(10).join(keys).encode()) == ORDER, 'order')
    with (out/'public.npz').open('xb') as f:
        np.savez(f, **dict(zip(('z', 'valid', 'pose', 'k', 'action', 'rgb'),
                               map(np.stack, zip(*physical)), strict=True)))
    store(out/'index.json', roster)
    store(out/'done.json', dict(pin=PIN, order=ORDER, public=sha(out/'public.npz'),
                                index=sha(out/'index.json'), histories=len(roster)))


if __name__ == '__main__':
    isolate(*map(Path, sys.argv[1:]))

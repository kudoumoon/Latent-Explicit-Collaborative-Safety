"""Independent CPU fixtures for the E4.17 FP64 point sweep and archive contract."""
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from experiments.E4_17_trajectory import gpu
from wms.spatial import distances


def fixture():
    rng = np.random.default_rng(8717)
    k = np.tile(np.array([[42., 0., 39.5], [0., 49., 29.5], [0., 0., 1.]]), (13, 1, 1))
    t = np.tile(np.eye(4), (13, 1, 1))
    t[:, :3, 3] = rng.uniform(-.1, .1, (13, 3))+[.7, -.9, 1.4]
    for i, angle in enumerate(np.linspace(-.17, .31, 13)):
        c, s = np.cos(angle), np.sin(angle)
        t[i, :3, :3] = [[1., 0., 0.], [0., -s, -c], [0., c, -s]]
    p = np.broadcast_to(t[-1, :3, 3], (16, 2, 3)).copy()
    p[1:, 1, :2] += rng.uniform(-.9, .9, (15, 2))
    d = rng.uniform(.10, 3., (13, 60, 80))
    valid = rng.uniform(size=d.shape) < .015
    valid[0] = False
    d[1] = .05
    return dict(K=k, camera_to_world=t, depth=d, valid=valid, paths=p)


def cpu_result(data):
    d2, mask = gpu._squared(data, np.arange(4800))
    d2[:, ~mask] = np.inf
    pixels = d2.argmin(2)
    counts = mask.sum(1)
    pixels[:, counts == 0] = -1
    return np.sqrt(d2.min(2))-.20, pixels, counts


class DenseTest(unittest.TestCase):
    def test_projection_sweep_and_pixel(self):
        data = fixture()
        gaps, pixels, counts = cpu_result(data)
        self.assertEqual(gaps.dtype, np.float64)
        self.assertEqual(counts[:2].tolist(), [0, 0])
        for i in range(2, 13):
            v, u = np.where(data['valid'][i] & (data['depth'][i] > .05))
            d = data['depth'][i, v, u]
            cam = np.column_stack([u, v, np.ones(len(u))]) @ np.linalg.inv(data['K'][i]).T
            xyz = cam*d[:, None]*[1., -1., -1.]
            pose = data['camera_to_world'][i]
            points = xyz @ pose[:3, :3].T+pose[:3, 3]
            self.assertEqual(counts[i], len(points))
            for j, path in enumerate(data['paths']):
                ref = distances(points, path, half=.30)-.20
                m = ref.argmin()
                self.assertAlmostEqual(gaps[j, i], ref[m], places=13)
                self.assertEqual(pixels[j, i], v[m]*80+u[m])

    def test_order_hashes_and_unmeasured_frames(self):
        data = fixture()
        result = gpu._pack(cpu_result(data))
        rev = cpu_result({k: a[::-1] for k, a in data.items()})
        restored = gpu._pack((rev[0][::-1, ::-1], rev[1][::-1, ::-1], rev[2][::-1]))
        self.assertEqual(result, restored)
        self.assertEqual(json.loads(gpu._json(result)), result)
        for key in ('gaps', 'pixels'):
            self.assertTrue(all(row[:2] == [None, None] for row in result[key]))
        self.assertEqual(len(result['frame_sha256']), 13)
        self.assertEqual(result['frame_sha256'][0], result['frame_sha256'][1])
        self.assertNotEqual(result['frame_sha256'][0], result['frame_sha256'][2])

    def test_empty_and_tie(self):
        data = fixture()
        data['valid'].fill(False)
        data['camera_to_world'][:] = np.eye(4)
        data['paths'].fill(0.)
        data['depth'][-1, 30, 39:41] = .30
        data['valid'][-1, 30, 39:41] = True
        gaps, pixels, counts = cpu_result(data)
        self.assertTrue((pixels[:, -1] == 30*80+39).all())
        self.assertTrue(np.isposinf(gaps[:, :-1]).all())
        gaps[:, -1] = np.nan
        with self.assertRaisesRegex(ValueError, 'frame minimum'):
            gpu._pack((gaps, pixels, counts))

    def test_strict_archive(self):
        data = fixture()
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'synthetic.npz'
            np.savez(path, **data)
            loaded, digest = gpu._read(path)
            self.assertEqual(digest, sha256(path.read_bytes()).hexdigest())
            for k, x in loaded.items():
                np.testing.assert_array_equal(x, data[k])
            p = data['paths'].copy()
            p[0, 1, 2] += .01
            for update, reason in [(dict(label=1), 'fields'), (dict(paths=p), 'horizontal'),
                                   (dict(K=data['K'].astype(np.float32)), 'precision')]:
                np.savez(path, **dict(data, **update))
                with self.assertRaisesRegex(ValueError, reason):
                    gpu._read(path)

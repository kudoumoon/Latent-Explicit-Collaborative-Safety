import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from experiments.E4_67C4_safety.witness import read_tile
from experiments.E4_67C25_response import rays as r


class SameRay(unittest.TestCase):
    def test_every_old_point_and_proof_precedence(self):
        a = np.ones(1024)
        b = a + .5
        old = np.arange(1024) < 2
        current = np.zeros_like(old)

        def state():
            return r.classify(a, b, old, current)['state']

        self.assertEqual(state(), 'LOCAL_REFUTATION')
        current[99] = True
        self.assertEqual(state(), 'PROVED')
        current[:] = False
        for delta in (-.02, 0, r.d.EPS):
            b[1] = 1+delta
            self.assertEqual(state(), 'CHECKED_MISS')
            self.assertEqual(r.classify(a, b, old, current)['min_pixel'], 1)
        b[1] = np.nextafter(1+r.d.EPS, 2)
        self.assertEqual(state(), 'LOCAL_REFUTATION')
        old[:] = False
        self.assertEqual(state(), 'CHECKED_MISS')
        for bad in (0., np.nan, np.inf):
            b[30] = bad
            with self.assertRaisesRegex(ValueError, 'invalid paid'):
                state()

    def setUp(self):
        self.pose = np.array([[1., 0, 0, 0], [0, 0, 1., -.3], [0, -1., 0, 1], [0, 0, 0, 1]])
        self.axis = np.array([0., 1.])
        self.tile = 7*26+13
        self.past = np.full((480, 832), 3.)
        self.fresh = self.past.copy()
        self.past[239, 416] = 1.02
        self.fresh[239, 384] = 1.02

    def test_length_and_tile_scope(self):
        for tile in (self.tile, self.tile-1):
            for j, length in enumerate(r.d.LENGTHS):
                result = r.compare(self.past, self.fresh, tile, self.pose, self.axis, length)
                for k, image in [('old', self.past), ('fresh', self.fresh)]:
                    ref = read_tile(image, tile, self.pose, self.axis)
                    self.assertEqual(result[k], ref['count'][j])
                if tile == self.tile:
                    expected = 'CHECKED_MISS' if j == 0 else 'LOCAL_REFUTATION'
                    self.assertEqual(result['state'], expected)

    def test_paid_only_seal_and_second_site(self):
        pos = np.full((2, 1, 2, 3), -1, np.int16)
        pos[:, 0, 0, 2] = [4, 3]
        points = pos.copy()
        points[:, 0, 0, 2] = [0, 1]
        ids = np.array([[r.d.slate(self.tile), r.d.slate(self.tile+6)]])
        base = np.full((1, 2, 3), 'REJECT')
        base[0, 0, 2] = 'PASS'
        truth = np.full(base.shape, 'PENETRATION')
        obs = dict(axes=np.stack([self.axis]*2), loc=ids[0, :, 4], old=self.past)
        cam = dict(camera_cv=np.stack([self.pose]*13), K_rgb=r.d.K, t_s=np.arange(13)/24)
        files = {'numeric/000.npz': cam, '000.npz': obs, 'new000.npz': dict(fresh=self.fresh)}
        with TemporaryDirectory() as tmp, patch.object(r.d, 'N', 1), patch.object(r.d, 'Archive') as arch:
            arch.return_value.numeric.side_effect = lambda name, keys: files[name]
            root = Path(tmp)
            out = root/'out'
            out.mkdir()
            (root/'exit').write_text('0')
            decisions = {m+'_'+k: x for m in r.POLICIES for k, x in
                         [('position', pos), ('points', points)]}
            private = dict(truth=truth, base=base, ids=ids, event=np.array(['test']))
            pin = r.dump(root/'done.json', dict(
                decisions=r.d.seal(root/'decisions.npz', decisions),
                private=r.d.seal(root/'private.npz', private),
                inputs=dict(sources=r.d.RUNS), script=r.digest(Path(r.__file__).with_name('chosen.py'))))
            load = r._npz

            def checked(file, *args):
                if file.name == 'private.npz':
                    self.assertTrue((out/'events.npz').is_file())
                return load(file, *args)

            with patch.object(r, '_npz', side_effect=checked):
                r.main(out, root, root, pin)
            meta = json.loads((out/'done.json').read_text())
            self.assertEqual(meta['events'], r.digest(out/'events.npz'))
            result = json.loads((out/'summary.json').read_text())['policies']['fixed']
            self.assertEqual(result['1']['states']['UNKNOWN'], 5)
            self.assertEqual(result['1']['states']['LOCAL_REFUTATION'], 1)
            self.assertEqual(result['1']['still_unsafe_pass'], 1)
            self.assertEqual(result['2']['still_unsafe_pass'], 0)
            self.assertEqual(result['refuted_then_proved_elsewhere'], 1)
            positions, counts = r.read_receipts(root, r.check(root, pin))
            counts[:, 1, 0, 0, 2] = 0
            with self.assertRaisesRegex(ValueError, 'paid count'):
                r.extract(arch.return_value, positions, counts)
            cam['camera_cv'][8, 0, 3] += .01
            with self.assertRaisesRegex(ValueError, 'matched camera'):
                r.extract(arch.return_value, positions, counts)

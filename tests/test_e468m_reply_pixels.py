"""Synthetic observations only."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from experiments.E4_68M_relations import reply_pixels as rp


class ReplyPixels(unittest.TestCase):
    ids = np.arange(33, 195)

    def test_order_duplicates_and_empty(self):
        rows = [dict(trial=i) for i in range(195)]
        native = {i: dict(trial=i) for i in self.ids}
        calls = []

        def read(root, row, original, public, h, index):
            self.assertEqual(row['trial'], original['trial'])
            self.assertEqual(h, original['trial'])
            t, y, x = index
            calls.append((h, len(t)))
            return h*1000 + t + y/1000 + x/1.e6

        q = np.array([[194, 48, 359, 623], [33, 24, 0, 0],
                      [194, 48, 359, 623], [33, 24, 6, 5]], np.int32)
        with patch.object(rp, '_public'), patch.object(rp.expand, 'roster',
                          return_value=(rows, native)), patch.object(rp, '_read_history', read):
            result = rp.fetch('.', '.', '.', self.ids, q)
            empty = rp.fetch('.', '.', '.', self.ids, q[:0])
        self.assertEqual(calls, [(33, 2), (194, 1)])
        self.assertEqual(result.dtype, np.float64)
        self.assertEqual(empty.shape, (0,))
        np.testing.assert_allclose(result, [194048.359623, 33024., 194048.359623,
                                            33024.006005], rtol=0., atol=1.e-10)

    def test_reject_before_loading(self):
        bad = [[32, 24, 0, 0], [33, 23, 0, 0], [33, 49, 0, 0],
               [33, 48, -1, 0], [33, 48, 360, 0], [33, 48, 0, 624],
               [33, 48, 6, 6], [33, 24, 354, 618], [33., 24, 0, 0],
               [33, 24, 0]]
        with patch.object(rp, '_public') as load:
            for q in bad:
                with self.subTest(q=q), self.assertRaises(ValueError):
                    rp.fetch('.', '.', '.', self.ids, [q])
            for ids in (self.ids[::-1], self.ids[:-1], self.ids.astype(float),
                        np.repeat(33, 162)):
                with self.subTest(dtype=ids.dtype), self.assertRaises(ValueError):
                    rp.fetch('.', '.', '.', ids, [[33, 24, 0, 0]])
            load.assert_not_called()

    def test_public_pin_and_exact_stationary_roster(self):
        pose = np.tile(np.eye(4), (195, 49, 1, 1))
        pose[:33, 24, 0, 3] = .1
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp)
            np.savez(data/'public.npz', pose=pose, k=[], z=[], valid=[], action=[], rgb=[])
            receipt = data/'done.json'
            receipt.write_text(json.dumps(dict(public=rp.digest(data/'public.npz'))))
            with patch.object(rp.transfer.wide, 'DATA', rp.digest(receipt)):
                np.testing.assert_array_equal(rp._public(data, self.ids)['pose'], pose)
                with self.assertRaisesRegex(ValueError, 'eligible histories'):
                    rp._public(data, self.ids-1)
                (data/'public.npz').write_bytes(b'changed')
                with self.assertRaisesRegex(ValueError, 'public observations'):
                    rp._public(data, self.ids)

    def test_native_read_and_identity_checks(self):
        shape = rp.SHAPE[1:]
        depth = np.zeros(shape, np.float32)
        depth[24, 5, 6], depth[48, 6, 5], depth[48, 6, 6] = 1.25, 3.5, 2.
        raw = dict(rgb=np.broadcast_to(np.uint8(0), (*shape, 3)),
                   camera_cv=np.tile(np.eye(4), (49, 1, 1)), t_s=np.arange(49)/24,
                   K_rgb=np.array([[300., 0., 311.5], [0., 300., 179.5], [0., 0., 1.]]),
                   actions_m=np.zeros((34, 3)), depth_m=depth, valid=depth > 0)
        sample = rp.smb.checked(raw, 'diverse', True)
        fields = {k: dict(shape=list(v.shape), dtype=v.dtype.str, nbytes=v.nbytes,
                          array_sha256=rp.expand.digest(memoryview(np.ascontiguousarray(v)).cast('B')))
                  for k, v in sample.items()}
        _, centres = rp.expand.sensor_views(sample)
        public = {k: v[None] for k, v in centres.items()}
        index = tuple(np.array([[24, 5, 6], [48, 6, 5], [48, 1, 1]]).T)
        with tempfile.TemporaryDirectory() as tmp, patch.object(rp.smb_diverse, 'load',
                                                                return_value=raw):
            path = Path(tmp).resolve()
            cal = path/'calibration.json'
            cal.write_text(json.dumps(dict(intact=True, query_index=48, fields=fields)))
            row = dict(path=str(path), calibration_sha256=rp.digest(cal))
            args = (path, row, {}, public, 0, index)
            z = rp._read_history(*args)
            np.testing.assert_array_equal(z, [1.25, 3.5, 0.])
            self.assertEqual(z.dtype, np.float64)
            public['z'][0, 48, 0, 0] = 5.
            with self.assertRaisesRegex(ValueError, 'sensor alignment'):
                rp._read_history(*args)
            cal.write_text('{}')
            with self.assertRaisesRegex(ValueError, 'digest'):
                rp._read_history(*args)

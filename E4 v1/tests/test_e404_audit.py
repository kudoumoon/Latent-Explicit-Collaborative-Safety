import pathlib
import tempfile
import unittest

import numpy as np

from experiments.E4_04_range import audit as a


class AuditTests(unittest.TestCase):
    def test_round_to_even_and_actual_pose(self):
        vals = [1., 1+1/256, 1+3/256, -1-1/256]
        np.testing.assert_array_equal(a.bf16_nearest(vals), [1., 1., 1+1/64, -1.])
        q = dict(side='left', cm=50, view_x=[.050048828125,.10009765625,.150390625,.2001953125],
                 code=[36]*4)
        self.assertAlmostEqual(a.check_camera(q), .50048828125)
        q['view_x'][0] *= -1
        with self.assertRaises(ValueError):
            a.check_camera(q)

    def test_previous_norms(self):
        q = dict(delta={k: dict(na=2.) for k in a.TARGETS}, hashes={k: 'a' for k in a.TARGETS},
                 adjacent={k: dict(na=2., nb=3., diff=1., delta=.4) for k in a.TARGETS})
        prev = dict(delta={k: dict(na=3.) for k in a.TARGETS}, hashes={k:'b' for k in a.TARGETS})
        a.check_adjacent(q, prev)
        prev['delta']['27']['na'] += .001
        with self.assertRaisesRegex(ValueError, 'reference'):
            a.check_adjacent(q, prev)
        with self.assertRaisesRegex(ValueError, 'previous'):
            a.check_adjacent(q, None)

    def test_private_hash_and_shape(self):
        with tempfile.TemporaryDirectory() as folder:
            path = pathlib.Path(folder)/'x.npz'
            x = np.ones((4, 2, 2, 2048), dtype=np.float32)
            np.savez(path, **{'27': x, '33': x})
            expected = a.digest(path.read_bytes())
            a.verify_pooled(path, expected)
            np.savez(path, **{'27': x, '33': x[0]})
            with self.assertRaisesRegex(ValueError, 'digest'):
                a.verify_pooled(path, expected)
            with self.assertRaisesRegex(ValueError, 'format'):
                a.verify_pooled(path, a.digest(path.read_bytes()))

    def test_inclusive_contacts_in_rounding(self):
        panel = [dict(world='L', seed=i, meta=dict(near_x=x)) for i, x in enumerate([.699, .701])]
        exact = {str(cm): cm/100 for cm in a.GRID}
        self.assertEqual(a.rounding(panel, exact), [])
        shifted = a.rounding(panel, dict(exact, **{'50': .5025}))
        self.assertEqual([r['nominal'] for r in shifted], ['CONTACT']*2)
        self.assertEqual([r['rounded'] for r in shifted], ['PENETRATION']*2)

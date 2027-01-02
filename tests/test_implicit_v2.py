import unittest

import numpy as np

from wms.implicit_v2 import CELLS, addresses, summarise, validate_request


class ImplicitV2Test(unittest.TestCase):
    def setUp(self):
        self.hard = np.zeros((3, CELLS))
        self.soft = np.zeros_like(self.hard)
        self.r = dict(action=np.array([1., 0., 0.]), basis=np.eye(3)[:, :2],
                      pose=np.tile(np.eye(4), (49, 1, 1)), k=np.eye(3), z=np.ones((49, 30, 52)))

        self.r["k"][:2, 2] = [311.5, 179.5]

    def test_rotation_rejected_before_conversion(self):
        validate_request(self.r)
        self.r['pose'][24, 0, 0] = -1
        with self.assertRaisesRegex(ValueError, 'moving camera'):
            validate_request(self.r)

    def test_unsafe_fields(self):
        for change in (dict(action=np.array([0., 0., 1.])), dict(truth='BLOCK'), dict(k=np.zeros((3, 3))), dict(z=self.r['z'][:-1]),
                       dict(action=np.full(3, np.nan)), dict(basis=np.zeros((3, 2)))):
            with self.assertRaises(ValueError):
                validate_request(dict(self.r, **change))

    def test_alert_without_nomination(self):
        x = summarise(np.full(3, .5), self.hard, self.soft)
        self.assertTrue(x.alert)
        self.assertIsNone(x.hard_site)
        self.assertEqual(x.soft_sites, ())

    def test_nomination_without_alert(self):
        self.soft[0, [4, 100]] = .1
        x = summarise(np.zeros(3), self.hard, self.soft)
        self.assertFalse(x.alert)
        self.assertEqual(x.soft_sites, (4, 100))

    def test_three_distinct_locations_and_vote_independence(self):
        self.hard[np.arange(3), [0, 1, 2]] = .9
        self.hard[:, 3] = .5
        scores = np.array([.5, .6, .7])
        x = summarise(scores, self.hard, self.soft)
        self.soft[:, 15:20] = .1
        y = summarise(scores, self.hard, self.soft)
        self.assertEqual(y.seed_sites, (0, 1, 2))
        self.assertEqual(y.hard_site, 3)
        self.assertEqual(y.soft_sites, (15, 16, 17, 18))
        self.assertEqual((x.probability, x.hard_site), (y.probability, y.hard_site))

    def test_nonfinite_mass(self):
        self.soft[0, 10] = np.nan
        with self.assertRaises(ValueError):
            summarise(np.zeros(3), self.hard, self.soft)

    def test_addresses_require_sensor_return(self):
        p = np.zeros((3, 3, 1, 225))
        p[:, :, 0, 2] = 1.
        neighbours = np.full((CELLS, 225), -1)
        with self.assertRaises(ValueError):
            addresses([0], neighbours, p, self.r['z'])
        neighbours[0, 2] = 52
        a = addresses([0], neighbours, p, self.r['z'])
        self.assertEqual([r['frame'] for r in a[0]], [24, 36, 42])
        self.r['z'][36, 1, 0] = 0.
        with self.assertRaises(ValueError):
            addresses([0], neighbours, p, self.r['z'])

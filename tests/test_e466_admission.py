import unittest
import numpy as np
from wms.safemove import validate, compare_views, requested


class Admission(unittest.TestCase):
    def setUp(self):
        self.x = dict(rgb=np.zeros((2, 2, 3, 3), np.uint8), t_s=np.arange(2),
                      camera_cv=np.array([np.eye(4)] * 2), K_rgb=np.eye(3),
                      command_m=np.ones(3), depth_m=np.ones((2, 2, 3)),
                      valid=np.ones((2, 2, 3), bool))

    def test_single(self):
        self.assertEqual(requested(validate(self.x, depth=True, bank=False)).shape, (3,))
        for k, v in [('id', np.ones(1)), ('valid', ~self.x['valid']),
                     ('t_s', np.ones(2)), ('depth_uv', np.ones(1)),
                     ('camera_cv', -self.x['camera_cv']), ('command_m', np.array([np.nan]*3))]:
            with self.subTest(field=k), self.assertRaises(ValueError):
                validate({**self.x, k:v}, depth=True, bank=False)

    def test_views(self):
        rgb = {k:v for k,v in self.x.items() if k not in ('valid', 'depth_m')}
        last = {k:v[-1:] if k in ('rgb', 'camera_cv', 'depth_m', 'valid') else v
                for k,v in self.x.items()}
        last['t_s'] = np.zeros(1)
        compare_views(self.x, rgb, last)
        with self.assertRaises(ValueError):
            compare_views(self.x, self.x, last)
        last['command_m'] = np.zeros(3)
        with self.assertRaises(ValueError):
            compare_views(self.x, rgb, last)

    def test_bank(self):
        self.x.pop('command_m')
        self.x['actions_m'] = np.zeros((34, 3))
        validate(self.x, depth=True, bank=True)
        self.x['actions_m'][1, 0] = 1
        with self.assertRaises(ValueError):
            validate(self.x, depth=True, bank=True)

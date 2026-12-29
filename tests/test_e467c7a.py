import unittest
import numpy as np

from experiments.E4_67C7A_registration.predict import transform, template_mean


class TestRegistration(unittest.TestCase):
    def test_axes(self):
        t, r, c, h = np.indices((3, 15, 26, 8))
        x = t + r*2. + c*4 + h/4
        d = dict(transform(x, np.zeros_like(x)))
        self.assertEqual(len(d), 34)
        np.testing.assert_allclose(d['full'], d['axis'])
        np.testing.assert_allclose(d['full'], d['static'])
        np.testing.assert_allclose(d['slot'], d['template'])
        np.testing.assert_allclose(d['row'][0], d['row'][25])
        self.assertNotEqual(d['row'][0, 0], d['row'][26, 0])
        self.assertNotEqual(d['slot'][0, 0], d['slot'][390, 0])
        self.assertEqual(d['global'][0, 0], d['global'][390, 0])
        self.assertNotEqual(d['global'][0, 0], d['global'][0, 1])
        self.assertAlmostEqual(d['scalar'].std(), 0.)

    def test_shift(self):
        x = np.arange(3*390*8).reshape(3, 15, 26, 8)
        d = dict(transform(x, x*0))
        for k in range(1, 26):
            shifted = d[f'roll{k:02}'].reshape(x.shape)
            np.testing.assert_array_equal(shifted[:, :, k], x[:, :, 0])
            np.testing.assert_array_equal(shifted.mean(2), x.mean(2))

    def test_template(self):
        self.assertEqual(template_mean({2: [0., 2.], 1: [5.]}), 3.)
        with self.assertRaises(ValueError):
            template_mean({})

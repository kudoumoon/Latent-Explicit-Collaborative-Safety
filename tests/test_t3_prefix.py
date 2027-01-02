import unittest
import numpy as np

from wms.static_prefix import first_entry


class TestPrefix(unittest.TestCase):
    def test_domain(self):
        p = np.array([[0., -.5, 0.], [.199, .3, 0.], [0., .8, .3]])
        result, a = first_entry('S', p, np.array([0., 1.]))
        self.assertTrue(np.isinf(a[:2]).all())
        self.assertEqual(result.pixel, 2)
        self.assertFalse(result.supports('S', result.start, applicable=True))
        self.assertTrue(result.supports('S', .8, applicable=True))
        self.assertFalse(result.supports('S', .8, applicable=False))
        with self.assertRaises(ValueError):
            result.supports('new', .8, applicable=True)
        with self.assertRaises(ValueError):
            first_entry('S', p, np.array([0., 0.]))

    def test_absent(self):
        record, _ = first_entry('S', np.empty((0, 3)), np.array([1., 0.]))
        self.assertFalse(record.supports('S', 1., applicable=True))

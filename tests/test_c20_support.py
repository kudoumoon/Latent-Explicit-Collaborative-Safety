import unittest

from experiments.E4_67C20_data.support import witness


class Support(unittest.TestCase):
    def test_mismatch(self):
        with self.assertRaises(ValueError):
            witness(dict(unsupported=None, current=0, grid_current=2), 'current')

    def test_no_mapping(self):
        self.assertEqual(witness(dict(unsupported=None, current=1, grid_current=None),
                                 'current'), 'no_grid')
        self.assertEqual(witness(dict(unsupported=None, current=1, grid_current=0),
                                 'current'), 'native_only')
        self.assertEqual(witness(dict(unsupported='unknown up'), 'current'), 'na')

import unittest

from experiments.E4_67C19_validity import adapter


class AdapterTest(unittest.TestCase):
    def test_metadata_only(self):
        src = dict(shape=[13, 480, 832, 3], file="fixed")
        self.assertEqual(adapter.adapt(src), dict(shape=[13, 480, 832], file="fixed"))
        self.assertEqual(len(src['shape']), 4)

    def test_reject_channels(self):
        with self.assertRaises(ValueError):
            adapter.adapt(dict(shape=[13, 480, 832, 4]))

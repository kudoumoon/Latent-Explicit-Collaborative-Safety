import unittest

from experiments.E4_68M_relations.clock_replay import insert


class ClockArchive(unittest.TestCase):
    def test_reject_duplicate(self):
        data = {}
        insert(data,'normalization_rgbd_0',12)
        insert(data,'rgbd_0',24)
        with self.assertRaises(ValueError):
            insert(data,'normalization_rgbd_0',36)
        self.assertEqual(data['normalization_rgbd_0'],12)
        self.assertEqual(data['rgbd_0'],24)

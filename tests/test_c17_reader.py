import unittest

from experiments.E4_67C17_intent import reader


class ReaderTest(unittest.TestCase):
    def test_bounds(self):
        obj = reader.Dynamic.__new__(reader.Dynamic)
        for j in (-1, 34):
            with self.assertRaises(ValueError):
                obj.one(None, j)
        for i in (-1, 90):
            with self.assertRaises(ValueError):
                obj.history(i)
        for k in (-1, 18720):
            with self.assertRaises(ValueError):
                reader.source(k)

    def test_mapping(self):
        point = reader.source(1560+52+3)
        self.assertEqual(point['frame'], 4)
        self.assertEqual(point['pixel_uv'], [42, 18])

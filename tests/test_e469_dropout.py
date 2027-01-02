import unittest
from experiments.E4_69_system import dropout as d


class MissingPacket(unittest.TestCase):
    def test_no_stitch(self):
        r = dict(timely=[4,5],primary=[3,5],added=[4])
        self.assertEqual(d.support(r,'first'),[])
        self.assertIsNone(d.stress(d.support(r,'joint'),1)[3])
        self.assertTrue(all(d.stress([2,4],1)))
        self.assertFalse(all(d.stress([2,4],2)))
        self.assertTrue(all(d.stress([2,5],2)))

    def test_last_and_empty(self):
        self.assertEqual(d.stress([],1),[None]*17)
        self.assertIsNone(d.stress([17],2)[-1])
        with self.assertRaises(ValueError):
            d.support(dict(timely=[4],primary=[2],added=[4]),'joint')

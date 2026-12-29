import unittest
import torch

from experiments.E4_67C25_response.serve import Reply, Review


class Model:
    def __call__(self, **x):
        return torch.zeros(1, 1), torch.tensor([[[2., 1., -1.]]]), None

    def conditional(self, q, state, miss):
        return -q if miss.any() else q


class Online(unittest.TestCase):
    def reader(self):
        x = dict(mask=torch.ones((1, 1, 3), dtype=torch.bool))
        o = Review(Model(), x)
        self.assertEqual(o.request()[0], 0)
        return o

    def test_partial(self):
        o = self.reader()
        before = o.risk()
        o.accept(0, Reply.UNKNOWN)
        self.assertEqual(o.risk(), before)
        self.assertEqual(o.request()[0], 1)
        o.accept(1, Reply.CHECKED_MISS)
        self.assertLess(o.risk(), before)
        self.assertIsNone(o.request())
        self.assertFalse(o.proved)

    def test_miss(self):
        for reply in (Reply.CHECKED_MISS, Reply.REFUTED):
            o = self.reader()
            o.accept(0, reply)
            self.assertEqual(bool(o.refuted.any()), reply is Reply.REFUTED)
            self.assertLess(o.risk(), .5)
            self.assertEqual(o.request()[0], 2)

    def test_hit(self):
        o = self.reader()
        with self.assertRaises(ValueError):
            o.accept(1, Reply.PROVED)
        o.accept(0, Reply.PROVED)
        self.assertTrue(o.proved)
        self.assertIsNone(o.request())

import unittest
import torch
from experiments.E4_67C24_reader.model import Reader, rank
from experiments.E4_67C24_reader.review import Review, Reply


class TestReview(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(44)
        net = Reader(2, 7, 5).double()
        inputs = dict(h=torch.randn(1, 6, 2, 7, dtype=torch.double),
                      index=torch.arange(6)[None, None, :],
                      geo=torch.randn(1, 1, 6, 5, dtype=torch.double),
                      moves=torch.ones(1, 1, 2, dtype=torch.double),
                      segment=torch.rand(1, 1, 6, 4, dtype=torch.double),
                      mask=torch.ones(1, 1, 6, dtype=torch.bool))
        self.review = Review(net, inputs)

    def test_all_misses_match_blind_order(self):
        q = self.review
        expected = rank(q.model, q.first, q.state, q.mask, 4).flatten().tolist()
        for i in expected:
            self.assertEqual(q.request(), i)
            q.accept(i, Reply.CHECKED_MISS)
        self.assertIsNone(q.request())
        self.assertFalse(q.refuted.any())

    def test_absence_is_not_a_refutation(self):
        q = self.review
        first = q.request()
        q.accept(first, Reply.UNKNOWN)
        self.assertFalse(q.missed.any())
        self.assertFalse(q.refuted.any())
        second = q.request()
        self.assertNotEqual(first, second)
        q.accept(second, Reply.REFUTED)
        self.assertTrue(q.refuted[..., second])
        q.accept(q.request(), Reply.PROVED)
        self.assertIsNone(q.request())

    def test_unrequested(self):
        q = self.review
        i = q.request()
        with self.assertRaises(RuntimeError):
            q.request()
        with self.assertRaises(ValueError):
            q.accept(i+1, Reply.PROVED)

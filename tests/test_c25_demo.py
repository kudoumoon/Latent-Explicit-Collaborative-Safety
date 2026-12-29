import unittest
import torch

from experiments.E4_67C25_response.demo import one


class Mock:
    def __call__(self, **x):
        return torch.tensor([[-10.]]), torch.arange(-5., 4.).reshape(1, 1, 9), None

    def conditional(self, q, state, missed):
        return -q


class TestReplay(unittest.TestCase):
    def test_preserve_request(self):
        x = {'mask': torch.ones(1, 1, 9, dtype=torch.bool)}
        got = []
        def read(i):
            got.append(i)
            return int(i == 0)
        a = one(Mock(), x, 'PASS', read, True, False, False)
        self.assertEqual((got, a['final']), ([4, 0], 'REJECT'))
        got.clear()
        b = one(Mock(), x, 'UNKNOWN', read, True, False, True)
        self.assertEqual((got, b['final']), ([4], 'UNKNOWN'))
        got.clear()
        self.assertEqual(one(Mock(), x, 'REJECT', read, True, False, False)['reads'], [])
        self.assertFalse(got)

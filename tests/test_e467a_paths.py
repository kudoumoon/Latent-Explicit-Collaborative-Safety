import unittest

import torch

from experiments.E4_67A_paths.factors import CELLS, ORDER, mix, changes


class Paths(unittest.TestCase):
    @staticmethod
    def make(n, x):
        return (torch.arange(n).reshape(1,1,n,1,1).bfloat16()+x,
                torch.tensor([x+20.]), torch.tensor([x+30.]).bfloat16())

    def test_grid(self):
        self.assertEqual(len(set(ORDER)), 10)
        self.assertEqual(set(ORDER), set(CELLS) | {'native0','native1'})
        for n in (8,12):
            sides = [self.make(n, x) for x in (0,50)]
            for key in CELLS:
                z, c, v = mix(sides, key)
                self.assertEqual(z.dtype, torch.bfloat16)
                self.assertEqual(c.item(), 20 + 50*int(key[0]))
                self.assertEqual(v.item(), 30 + 50*int(key[0]))
                expected = [int(key[0])] + [int(key[1])]*(n-5) + [int(key[2])]*4
                self.assertEqual(z.flatten().tolist(), [i+50*x for i,x in enumerate(expected)])
                z.zero_()
                c.zero_()
                v.zero_()
            self.assertEqual(sides[0][0].flatten().tolist(), list(range(n)))

    def test_unchanged_s(self):
        a = self.make(8,0)
        b = self.make(8,0)
        b[0][:,:,1] += 1
        self.assertEqual([k for k,v in changes(a,b).items() if v], ['P'])
        self.assertTrue(torch.equal(mix([a,b], '010')[0], b[0]))

    def test_bad_input(self):
        with self.assertRaises(ValueError):
            mix([self.make(8,0),self.make(12,1)], '100')
        with self.assertRaises(ValueError):
            mix([self.make(4,0),self.make(4,1)], '100')

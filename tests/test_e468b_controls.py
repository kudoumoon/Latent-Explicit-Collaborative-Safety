import unittest
import torch

from experiments.E4_68B_value import controls as c


class SplitInputs(unittest.TestCase):
    def test_remove_only_visual_stream(self):
        torch.manual_seed(1)
        x = torch.randn(2, 9, 4, 2, 2, 8).double()
        g = torch.randn(2, 3, 9, 12).double()
        for mode in c.MODES:
            model = c.reader(mode, 8)
            self.assertEqual(model.arm, 'split')
            self.assertEqual(torch.equal(model.observe(x, g), model.observe(-x, g)),
                             mode == 'geometry')

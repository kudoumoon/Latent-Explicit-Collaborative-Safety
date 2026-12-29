import unittest
import torch
from experiments.E4_68D_update.interaction import Interaction


class Feedback(unittest.TestCase):
    def test_only_selected_site(self):
        torch.manual_seed(1)
        m = Interaction().double()
        h = torch.randn(2,3,9,20,dtype=torch.double)
        flags = torch.zeros(h.shape[:-1],dtype=torch.bool)
        gap = torch.zeros_like(flags,dtype=torch.double)
        a = m.aggregate(h,flags)
        gap[1,1,0] = .75
        b = m.aggregate(h,flags,distance=gap)
        for before, after in zip(a,b):
            diff = before-after
            self.assertTrue(diff[1,1,1].abs().sum() > 0)
            if diff.ndim == 4:
                self.assertTrue(diff[1,1,1,1:].std() > 0)
            diff[1,1,1] = 0
            self.assertFalse(diff.any())

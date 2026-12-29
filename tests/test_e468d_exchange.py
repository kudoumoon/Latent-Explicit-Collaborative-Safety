import unittest
import torch
from experiments.E4_68D_update.exchange import transfer


class Exchange(unittest.TestCase):
    def test_decomposition(self):
        x = torch.arange(2*9*4*2*2*4,dtype=torch.double).reshape(2,9,4,2,2,4)
        x[0,:,:,1] *= 2
        selected = torch.arange(9).numpy() < 3
        parts = transfer(x,selected,torch.tensor([1,2]))
        torch.testing.assert_close(parts['group'],parts['common']+parts['difference']-x)
        torch.testing.assert_close(parts['group']+parts['rest']-x, x.flip(0))
        torch.testing.assert_close(parts['difference'].mean(-3),x.mean(-3))

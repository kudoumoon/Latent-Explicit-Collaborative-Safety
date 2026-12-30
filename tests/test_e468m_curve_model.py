import unittest
import torch

from experiments.E4_68M_relations.curve_model import ARMS, Curve, read, relative


class ResponseField(unittest.TestCase):
    def test_direction_and_stop(self):
        center = torch.tensor([[[.5,.1,0.], [.5,-.1,0.]]])
        action = torch.tensor([[[0.,0.,0.], [1.,0.,0.]]])
        d, time, direction = relative(center, action)
        torch.testing.assert_close(time, torch.tensor([[[0.,0.],[.5,.5]]]))
        torch.testing.assert_close(d[:, 1], torch.tensor([[.1,.1]]))
        torch.testing.assert_close(direction[0, 1, :, 1], torch.tensor([1.,-1.]))
        coeff = torch.zeros((1,2,5))
        valid = torch.tensor([[True,False]])
        left = read(center, action, valid, coeff)
        coeff[0, :, 3] = 1.
        right = read(center, action, valid, coeff)
        torch.testing.assert_close(right['gap']-left['gap'], torch.tensor([[0., .1]]))
        self.assertTrue(torch.equal(left['support'].softmax(-1)[..., 1], torch.zeros(1,2)))

    def test_mechanism_scope(self):
        torch.manual_seed(6813)
        b, n = 3, 6
        obs = torch.randn(b, 5, n, 16)
        ids = torch.arange(n, dtype=torch.int32)[None,None,:,None].expand(b,5,-1,4)
        x = (obs, ids, torch.full(ids.shape, .25), torch.randn(b,n,3),
             torch.randn(b,4,3), torch.ones(b,n,dtype=torch.bool))
        h = torch.randn(b,5,n,9,requires_grad=True)
        for arm in ARMS:
            net = Curve(arm, channels=9)
            scores = net(h, x)
            self.assertTrue(torch.isfinite(scores['gap']).all())
            perm = torch.tensor([2,1,3,0])
            alt = net(h, (*x[:4], x[4][:,perm], x[5]))
            torch.testing.assert_close(alt['gap'], scores['gap'][:,perm])
            scores['gap'].sum().backward()
            if arm == 'geometry':
                self.assertIsNone(h.grad)
            elif arm == 'single':
                self.assertTrue((h.grad[:,:4] == 0).all())
            else:
                self.assertTrue((h.grad.abs().sum((0,2,3)) > 0).all())
            h.grad = None

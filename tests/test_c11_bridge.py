import unittest
import numpy as np
from experiments.E4_67C11_value import bridge_train as bridge
from experiments.E4_67C11_value.physical_value import fixed


class BridgeTest(unittest.TestCase):
    def test_swaps(self):
        peer = np.array([[1, 2, 0], [2, 0, 1]])
        # Tens represent depth history and units represent the plan owner.
        owner = np.arange(3)
        x = np.r_[99, 11*owner]
        s = {('h', j): 10*owner+p for j, p in enumerate(peer, 1)}
        versions = dict(bridge.variants(x, s, peer, 'h', 1))
        for j, p in enumerate(peer, 1):
            np.testing.assert_array_equal(versions[f's{j}'], 10*owner+p)
            np.testing.assert_array_equal(versions[f'd{j}'], 10*p+owner)
            np.testing.assert_array_equal(versions[f'b{j}'], 11*p)

    def test_proposal_centres(self):
        a = np.random.default_rng(12).normal(size=(3, 34, 3))
        a[:, :, 1] = 0.
        p = np.tile(fixed(), (3, 1, 1))
        x = bridge.address(p, a)
        self.assertEqual(x.shape, (3, 34, 96))
        np.testing.assert_array_equal(bridge.address(p[:, :, ::-1], a[:, ::-1]), x[:, ::-1])
        p[2, 0] += 1560
        with self.assertRaises(ValueError):
            bridge.address(p, a)

    def test_zero_exposure(self):
        x = np.zeros((2, 34, 2))
        x[1, 3] = [2, 1]
        expected = np.zeros_like(x[..., 0])
        expected[1, 3] = -1.
        np.testing.assert_array_equal(bridge.read(x, np.array([-1., 1.])), expected)

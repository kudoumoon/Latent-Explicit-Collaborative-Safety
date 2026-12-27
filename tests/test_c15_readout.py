import unittest
import numpy as np

from experiments.E4_67C15_sources import readout


class ReadoutTest(unittest.TestCase):
    def test_numerical_path_after_npz_roundtrip(self):
        gen = np.random.default_rng(1503)
        actions = gen.normal(size=(34, 3))
        r = readout.b.link.proximity(gen.normal(size=(144, 3)), gen.normal(size=(144, 5, 2)),
                                      actions[:, [0, 2]])
        source = np.stack([1./(1.+(r/.2)**2)]*2)
        restored = readout.motion_layout(source.copy())
        self.assertEqual(source.strides, restored.strides)
        q = gen.normal(size=(2, 144, 4))

        def terms(x):
            return np.einsum('hait,hit->hai', readout.b.centre(x), q)/144

        self.assertEqual(terms(source).tobytes(), terms(restored).tobytes())

    def test_missing_proof_is_not_hit(self):
        x = np.array([[0, 12], [1, 4]])
        use = dict(BLOCK=np.ones_like(x, bool))
        y = readout.locate(dict(H=x, near=x[::-1]), use, np.array([[0, 0], [3, 3]]),
                           np.array([0, 1]))
        self.assertEqual([y[str(i)]['H']['BLOCK']['hits'] for i in (1, 4, 12)], [1, 2, 3])
        self.assertEqual(y['4']['H']['vs']['near']['gained'], 2)
        self.assertEqual(y['4']['H']['vs']['near']['lost'], 2)
        self.assertEqual(y['12']['H']['BLOCK']['macro'], .75)

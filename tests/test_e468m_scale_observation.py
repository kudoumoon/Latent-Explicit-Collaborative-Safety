import unittest
import numpy as np

from experiments.E4_68M_relations import scale_observation as m


class ScaleObservation(unittest.TestCase):
    def test_entry_globals(self):
        import builtins
        import dis
        for op in dis.get_instructions(m.main):
            if op.opname == 'LOAD_GLOBAL':
                self.assertTrue(op.argval in vars(m) or hasattr(builtins, op.argval), op.argval)

    def test_input_separation(self):
        z = np.ones((1, 49, 1560))
        action = np.tile(np.eye(3)[:2], (17, 1))[None]
        data = dict(z=z, k=np.eye(3)[None], action=action)
        def features():
            old = m.read.weights(z[0], data['k'][0], action[0])[1][None]
            return m.geometry(data, [0], np.ones((1, 34, 3)), old)
        first = features()
        z[0, 24] *= 2
        after = features()
        self.assertEqual(after['geometry'].shape, (1, 34, 51))
        np.testing.assert_array_equal(first['current'], after['current'])
        self.assertGreater(abs(first['geometry']-after['geometry']).max(), 0.)

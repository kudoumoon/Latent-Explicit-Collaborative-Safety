import unittest
import numpy as np

from wms.compression import compress
from wms.spatial import Body, Config, SpatialMemory, SURF, FREE, INDEX, Snapshot, _target_cells


class CompressionTests(unittest.TestCase):
    def test_loss_of_only_witness(self):
        path = np.array([[0., 0., 1.], [1., 0., 1.]])
        surface = np.zeros(2, SURF)
        surface['p'] = [[0., 1., 1.], [1.198, 0., 1.30]]
        cells = _target_cells(path, Body(), .15)
        free = np.zeros(len(cells), FREE)
        free['cell'] = cells
        state = Snapshot(Config(), 0, 0., tuple(path[0]), surface, free, np.empty(0, INDEX))

        def decision(s):
            return s.query('test', path)['decision']

        self.assertEqual(decision(state), 'REJECT')
        self.assertEqual(decision(compress(state, 1, 1600, 'plain')), 'PASS')
        filtered = compress(state, 1, 1600, 'local')
        self.assertEqual(decision(filtered), 'UNKNOWN')
        self.assertFalse(np.shares_memory(state.surface, filtered.surface))
        self.assertFalse(np.shares_memory(state.free, filtered.free))
        self.assertEqual(decision(compress(state, 2, 1600, 'local')), 'REJECT')

    def test_no_silent_invalid_state(self):
        with self.assertRaises(ValueError):
            compress(SpatialMemory().snapshot(), 1, 1, 'local')

    def test_contact_and_penetration_share_sampled_cells(self):
        from experiments.E2_08_memory.scenes import _commands
        for sign in (-1, 1):
            paths = _commands(np.array([0., 0., 1.]), ['line_a', 'line_b'])
            a, b = [_target_cells(p * [sign, 1, 1], Body(), .15) for p in paths.values()]
            self.assertEqual(len(a), 126)
            np.testing.assert_array_equal(a, b)

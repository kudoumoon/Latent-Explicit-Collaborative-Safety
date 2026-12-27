import unittest

import numpy as np

from experiments.E4_67C14_relations import surface_age as age


class TestSurfaceAge(unittest.TestCase):
    def test_measured_to_query_then_future(self):
        # The three old points reach query x = 0, -1, +1 respectively.
        cfg = dict(mech='curved_arc', param=0., theta0=0., v0=1., p0=[0., 0.])
        xyz = np.array([[-1., 0., 1.], [-2., 0., 1.], [0., 0., 1.]])
        z = age.evaluate(xyz, -np.ones(3), np.zeros(3), np.zeros((1, 2)), cfg, .2)
        np.testing.assert_array_equal(z[:, 0] < .199, [[0, 1, 1, 1], [0, 0, 1, 1], [1, 0, 0, 0]])

    def test_arc_is_not_linear_translation(self):
        # A point on the centre path turns through pi/2 to get to the origin.
        cfg = dict(mech='curved_arc', param=1., theta0=0., v0=np.pi/2, p0=[-1., -1.])
        xyz = np.array([[-2., 0., 1.]])
        z = age.evaluate(xyz, np.array([-1.]), np.zeros(1), np.zeros((1, 2)), cfg, .2)
        np.testing.assert_array_equal(z[0, 0] < .199, [0, 0, 0, 1])

    def test_vertical_distance_tolerance_and_nodes(self):
        axes = np.zeros((1, 121, 2))
        axes[0, :, 0] = np.arange(121)
        d = age.margin(np.array([[35., .189], [35., .189], [35.5, 0.], [120., 0.]]),
                       np.array([1., 1., 1., 1.5]), np.array([.01, .009, 0., 0.]), axes)
        np.testing.assert_array_equal(d[:, 0] < .199, [0, 1, 0, 0])
        self.assertGreater(d[0, 0], .199)
        self.assertAlmostEqual(d[2, 0], .5+age.o.TOL)
        with self.assertRaises(ValueError):
            age.margin(np.zeros((1, 2)), np.ones(1), np.array([.0101]), axes)

    def test_address_replay_includes_unsupported(self):
        packed = np.zeros((2, 2, 1), np.uint8)
        packed[1, 0, 0] = 4
        args = np.array([1]), np.array([5])
        age.replay(np.array([[True, False]]), packed, *args)
        packed[0, 1, 0] = 1
        with self.assertRaises(ValueError):
            age.replay(np.array([[True, False]]), packed, *args)

    def test_changed_sources_and_empty_history(self):
        mask = np.array([[[1, 0, 0, 0]], [[0, 1, 0, 1]], [[1, 1, 0, 1]]], bool)
        counts = age.aggregate(np.array([0, 0, 1]), mask, 3)
        t = age.transitions(counts[:, 0])
        self.assertEqual(t['unsupported'], 1)
        self.assertEqual(t['any_hits'], [2, 2, 0, 2])
        row = t['changes']['hold_to_query']
        self.assertEqual(row['same_address'], [0, 1, 1, 1])
        self.assertEqual(row['any_address'], [1, 0, 0, 2])
        self.assertEqual(row['shared_candidates'], 1)
        self.assertEqual(row['disjoint_both'], 1)
        self.assertEqual(age.aggregate(np.array([], int), mask[:0], 3).sum(), 0)
        self.assertEqual(age.transitions(counts[:0, 0])['candidates'], 0)

    def test_pairs_keep_direction_and_repeated_block(self):
        hit = np.array([[[0, 1, 1, 1]], [[1, 0, 0, 0]], [[0, 0, 1, 0]]], bool)
        t = age.paired(hit, np.array([[0, 1], [0, 2]]))
        self.assertEqual(t['states'], [[1, 1, 0, 0], [0, 0, 2, 0], [0, 0, 1, 1], [0, 0, 2, 0]])
        self.assertEqual(t['changes']['hold_to_query'][1][2], 1)


if __name__ == '__main__':
    unittest.main()

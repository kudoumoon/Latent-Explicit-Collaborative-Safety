"""Synthetic tests only. No actor archive, action labels or trained inputs."""
import unittest
import numpy as np

from experiments.E4_67C14_relations import intervene as ev


class Intervention(unittest.TestCase):
    def fixture(self):
        probe = np.full((4, 9, 12), -1, np.int32)
        probe[0, 0, 0], probe[1, 0, 0], probe[3, 8, 0] = 5, 9, 7
        probe[0, 1:3, 0] = 8
        probe[1, 0, 1] = ev.c.CELLS+2
        ids = np.array([5, 7, 8, 9, ev.c.CELLS+2, -1], np.int32)
        count = np.array([1, 1, 2, 1, 1, 0], np.int16)
        proof = np.zeros(ev.SIZE, bool)
        proof[[5, 8, 30]] = True
        return probe, ids, count, proof, proof.copy(), np.ones(ev.SIZE, bool)

    def test_same_slot_multiplicity_exposure_and_unmatched(self):
        p, s = ev.match(*self.fixture())
        np.testing.assert_array_equal(p, [[5, 9]])
        self.assertEqual(s, [3, 2, 2, 1, 1, 1, 0])

    def test_no_raw_proof_as_control_or_missing_depth(self):
        data = self.fixture()
        data[4][9] = True
        p, s = ev.match(*data)
        np.testing.assert_array_equal(p, [[5, 7]])
        self.assertEqual(s[-1], 2)
        data[5][7] = False
        p, s = ev.match(*data)
        self.assertEqual(p.shape, (0, 2))
        self.assertEqual(s[4], 2)
        data[2][0] += 1
        with self.assertRaisesRegex(ValueError, 'probe counts'):
            ev.match(*data)

    def test_peer_and_stable_action_use_same_cells(self):
        probe, ids, count, raw, _, valid = self.fixture()
        address = np.broadcast_to(ids, (3, 2, len(ids))).copy()
        address[:, 1, 3] = 17
        x = dict(probe=np.broadcast_to(probe, (3, 2, 4, 9, 12)), address=address,
                 count=np.broadcast_to(count, address.shape),
                 donors=np.array([[1, 2, 0], [2, 0, 1]]), delta=np.zeros((1, 2, *address.shape)))
        x['delta'][0, 1, 0, 0, [0, 3]] = [-3., 2.]
        x['delta'][0, 1, 0, 1, [0, 3]] = [4., 7.]
        proof = np.zeros((3, 34, ev.SIZE), bool)
        proof[0, 0] = raw
        pairs = np.array([[0, 68], [0, 34]])
        row = np.array([[0, 68, 1, 69]])
        result = ev.treatments(x, pairs, row, proof, proof, np.tile(valid, (3, 1)))
        np.testing.assert_array_equal(result['shift'][:, 0], [[-3., 2.], [0., 0.]])
        np.testing.assert_array_equal(result['stable'][:, 0], [[4., 0.]])
        np.testing.assert_array_equal(result['overlap'], [[1, 0]])
        self.assertEqual(ev.population(result, dict(across=pairs))['matched']['unique'], 1)
        x['donors'][0, 0] = 2
        with self.assertRaisesRegex(ValueError, 'unique free donor'):
            ev.replace(x, 0, 2, result['matches'][:, 1:])

    def test_dangerous_risk_and_rectangle_drop_separate(self):
        z = np.array([[1., -1., -.5, -1.], [-1., -2., -3., -3.]])
        out = ev.outcomes(z, np.array([[-1.5, 0.], [0., 0.]]), np.array([[2., 0.], [0., 0.]]))
        self.assertEqual(out['target_drop'][0], 3.5)
        self.assertEqual(out['target_risk_drop'][0], 1.5)
        self.assertEqual(out['target_loss'].sum(), 1)
        self.assertEqual(out['target_stable_on'].sum(), 1)
        self.assertEqual(out['target_off'].sum(), 1)
        report = ev.stats(out, np.array([0, 3]), np.array([0, 1]))
        self.assertEqual(report['signs']['excess'], dict(plus=1, minus=0, tie=1))
        self.assertEqual(report['leave']['excess'], [0., 3.5])

    def test_zero_intervention_and_reused_candidates(self):
        rows = dict(across=np.array([[0, 34], [0, 68], [102, 136]]),
                    main=np.array([[0, 34, 1, 35]]))
        units = dict(across=np.array([0, 1, 3]), main=np.array([0]))
        effect = dict(parent=np.array([0]), stages=np.zeros((3, 7), int),
                      shift=np.zeros((3, 1, 2)), stable=np.zeros((1, 1, 2)))
        effect['shift'][:2, 0, 0] = [-2., 2.]
        effect['stages'][:2, 3] = 1
        r = ev.summary(np.zeros((6, 34)), effect, rows, units, np.arange(6), np.array([0, 1]), 0)
        self.assertEqual(r['unique']['signs']['excess']['tie'], 2)
        self.assertEqual(r['across']['matched']['n'], 2)
        self.assertEqual(r['across']['all']['n'], 3)
        self.assertEqual(ev.stats({}, np.empty(0), None), dict(n=0))

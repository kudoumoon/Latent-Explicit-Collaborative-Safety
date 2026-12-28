"""Small CPU-only checks of C22-A evidence routing and outcome accounting."""
import unittest
import numpy as np

from experiments.E4_67C22_segment import learn as a, learn_score as s


class Evidence(unittest.TestCase):
    def test_no_assignment_contact_and_counterevidence(self):
        roles = np.array([[0, 0, 1, -1]])
        gap = np.array([[[-.002, .001], [.1, -.001]]])
        direct = np.zeros((1, 4, 2, 1), bool)
        direct[0, 0, 0] = True
        observed = a.events(roles, gap, direct)
        np.testing.assert_array_equal(observed.sum(-1), 1)
        np.testing.assert_array_equal(observed.argmax(-1)[0, :, 0], [0, 1, 2, 3])
        np.testing.assert_array_equal(observed.argmax(-1)[0, :, 1], 3)
        direct[0, 3, 1] = True
        with self.assertRaisesRegex(ValueError, 'unattributed'):
            a.events(roles, gap, direct)

    def test_many_witnesses_and_no_duplicate_requests(self):
        x = np.zeros((1, 2, 12, 4))
        x[..., :5, 0] = [5, 4, 3, 2, 1]
        x[..., [0, 4, 6], 1] = 10
        np.testing.assert_array_equal(a.select(x, False)[0, 0], [0, 1, 4, 6])
        np.testing.assert_array_equal(a.select(x, True)[0, 1], [0, 1, 2, 3])
        self.assertTrue(np.isfinite(x).all())

    def test_teacher_mask_and_scene_exclusion(self):
        rng = np.random.default_rng(22)
        phi = rng.random((15, 6, 12, 12))
        y = np.tile([0, 1, 0, 0, -1, 1], (15, 1))
        ev = rng.random((15, 12, 6, 4)) > .5
        teacher = a.teach(phi, ev, y)[0]
        ev[:, :, 4] = ~ev[:, :, 4]
        np.testing.assert_array_equal(teacher, a.teach(phi, ev, y)[0])
        fold = np.arange(15)//3
        context, visual = rng.random((15, 12, 6)), rng.random((15, 12, 7))
        old = a.e.fit_sources(context, visual, teacher, fold)[0]
        teacher[fold == 2] += 1
        new = a.e.fit_sources(context, visual, teacher, fold)[0]
        np.testing.assert_array_equal(old[fold == 2], new[fold == 2])
        self.assertFalse(np.allclose(old[fold == 1], new[fold == 1]))

    def test_wrong_slot_position_and_no_cross_action(self):
        rng = np.random.default_rng(33)
        args = [rng.random(shape) for shape in ((2, 3, 7), (2, 3, 24, 12), (2, 24, 12),
                                               (2, 3, 24, 4))]
        idx, full = a.bind(*args)
        wrong, altered = a.bind(*args, misplaced=True)
        np.testing.assert_array_equal(idx//12, wrong//12)
        self.assertTrue((idx != wrong).all())
        np.testing.assert_array_equal(full[1], altered[1])
        self.assertFalse(np.array_equal(full[2], altered[2]))
        for k in (0, 1, 3):
            args[k] = args[k][:, :1]
        single, one = a.bind(*args)
        np.testing.assert_array_equal(idx[:, :1], single)
        for old, new in zip(full, one):
            np.testing.assert_array_equal(old[:, :1], new)

    def test_reversal_requires_two_distinct_witnesses(self):
        rows = np.array([[0, 34, 1, 35]])
        score = np.zeros((2, 34))
        score[0, :2], score[1, :2] = [1, -1], [-2, 2]
        hit = score > 0
        old = hit.copy()
        old[1, 1] = False
        rec = s.paired(rows, dict(H=score, other=score), dict(H=hit, other=old), hit[..., None],
                       np.zeros(2, int), np.zeros(2, int), True)
        self.assertEqual(rec['H']['strict_joint'], 1)
        self.assertEqual(rec['other']['joint'], 0)
        self.assertEqual(rec['other']['H_gain'], 1)

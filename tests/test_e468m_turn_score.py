"""M45 scoring tests with synthetic motion, actions and receipts."""
import unittest

import numpy as np

from experiments.E4_68M_relations import turn_score as s


class TurnScore(unittest.TestCase):
    def test_angles_and_rotation_domain(self):
        identity = np.broadcast_to(np.eye(3), (1, 3, 3, 3))
        quarter = np.broadcast_to([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]], identity.shape)
        s.rotation(identity, 1, mirror=True)
        s.rotation(quarter, 1)
        np.testing.assert_allclose(s.angle_deg(quarter, identity), 90.)
        np.testing.assert_allclose(s.angle_deg(quarter, quarter), 0.)
        np.testing.assert_allclose(s.angle_deg(quarter, quarter.swapaxes(-1, -2)), 180.)
        with self.assertRaises(ValueError):
            s.rotation(quarter, 1, mirror=True)
        for bad in (-identity, identity*2, identity*np.nan, identity[:, :2]):
            with self.assertRaises(ValueError):
                s.rotation(bad, 1)

    def test_teacher_direction_with_translation(self):
        point = np.array([[[0., 1., 1.], [1., 0., 2.], [0., 0., 1.], [0., 0., 2.]]])
        mask = np.ones(point.shape[:2], bool)
        quarter = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
        affine = np.zeros((1, 3, 3, 4))
        affine[..., :3] = quarter
        affine[..., 3] = [1., .2, .1]
        past = np.broadcast_to(point[:, None] @ quarter.T + affine[:, :, None, :, 3],
                               (1, 3, 4, 3))
        inverse = s.turn_probe.verify(point, past, affine, mask)
        args = (point, past, mask)
        np.testing.assert_allclose(s.teacher_check(*args, inverse, mask[:, 0]), 0., atol=1.e-10)
        with self.assertRaisesRegex(ValueError, 'direction'):
            s.teacher_check(*args, affine[..., :3], mask[:, 0])

    def test_all_six_mirror_outputs_checked(self):
        keys = ['hy_mirror_gap', 'hy_mirror_pick', 'own_hy_mirror', 'own_hy_mirror_risk',
                'common_hy_mirror', 'common_hy_mirror_risk']
        fields = {k: np.array([i]) for i, k in enumerate(keys)}
        baseline = {k.replace('_mirror', '_joint'): v for k, v in fields.items()}
        s.replay(fields, baseline)
        for k in keys:
            with self.subTest(field=k), self.assertRaisesRegex(ValueError, 'M35'):
                s.replay({**fields, k: fields[k]+1}, baseline)

    def test_pair_split_and_contact(self):
        y = np.zeros((4, 34), bool)
        y[0, 0] = y[2, 1] = True
        contact = np.zeros_like(y)
        contact[1, 0] = True
        labels = dict(danger=y, contact=contact, free=~(y | contact))
        pairs = np.array([[0, 1, 0], [2, 3, 1]])
        base = y.copy()
        base[1, 0] = True
        pred = y.copy()
        pred[2, 1] = False
        rows = s.subgroup(pred, base, pairs, labels, np.ones(4, bool))
        self.assertEqual(rows['all']['fixed_pairs'], 1)
        self.assertEqual(rows['all']['broken_pairs'], 1)
        self.assertEqual(rows['original']['lost'], dict(contact=1, danger=0, free=0))
        rows = s.subgroup(pred, base, pairs, labels, np.array([True, False, True, True]))
        self.assertEqual(rows['original']['pairs'], 0)
        self.assertEqual(rows['all']['lost'], dict(contact=0, danger=1, free=0))


if __name__ == '__main__':
    unittest.main()

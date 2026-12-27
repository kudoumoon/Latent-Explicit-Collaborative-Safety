import unittest

import numpy as np

from experiments.E4_67C14_relations import slate as s
from experiments.E4_67C14_relations.outcomes import G1


def observation():
    return dict(K_rgb=np.array([[300., 0., 312.], [0., 300., 180.], [0., 0., 1.]]),
                camera_cv=np.tile(np.eye(4), (49, 1, 1)), t_s=np.arange(49)/24,
                depth_m=np.zeros((49, 360, 624), np.float32))


class SlateTest(unittest.TestCase):
    def test_reprojection_and_support(self):
        x = observation()
        depth = x['depth_m']
        # A shift of 0.02 m at z=2 m projects three pixels to the right.
        x['camera_cv'][0, 0, 3] = .02
        row = 174
        for j, value in enumerate((3., 1., 2., 3., 1., 1.)):
            u = 9+12*j
            depth[0, row, u-3] = 2.
            depth[-1, row-1:row+2, u-1:u+2] = value
        depth[-1, row+1, 10] = 2.5
        depth[-1, row-1, 20] = 1.75
        depth[-1, row, 33] = 4.
        depth[-1, row+1, 46] = 0.
        depth[-1, row-1, 56] = 0.
        depth[0, row, 618] = .5  # projects beyond the image
        data = s.geometry(x)
        self.assertEqual(set(data), set(s.FIELDS))
        self.assertTrue(all(a.shape == (18720,) for a in data.values()))
        i = 14*52
        np.testing.assert_array_equal(data['positive'][i:i+6], [.5, 0, 0, 0, 0, 0])
        np.testing.assert_array_equal(data['negative'][i:i+6], [0, .25, 0, 0, 0, 1])
        for key, total in [('in_view', 6), ('patch_valid', 4), ('valid', 7)]:
            self.assertEqual(data[key].dtype, bool)
            self.assertEqual(data[key].sum(), total)
        self.assertFalse(data['in_view'][i+51])
        self.assertEqual(data['score'][i], data['near'][i]*.5/.66)
        self.assertEqual(np.count_nonzero(data['score']), 1)
        depth[-1, row, 9] = np.nan
        with self.assertRaisesRegex(ValueError, 'axial'):
            s.geometry(x)

    def test_spread_old_image_boundaries_and_ties(self):
        scores = np.zeros((2, 18720))
        first = (np.arange(3)[:, None]*520+np.arange(4)*13).ravel()
        scores[1, [519, 520, 521, 13, 12, 11]] = 1.
        expected = first.copy()
        expected[[0, 3]] = [11, 519]
        plan = s.spread(scores)
        np.testing.assert_array_equal(plan[0].reshape(12, 12), first+np.arange(12)[:, None]*1560)
        np.testing.assert_array_equal(plan[1, :12], expected)
        s.validate({'spread': plan}, 2)

    def test_all_plans_replay_and_missing(self):
        self.assertEqual(s.G1, G1)
        x = observation()
        x['depth_m'][0, 174, [318, 330]] = 2.
        x['depth_m'][-1, 173:176, 317:320] = 1.
        x['depth_m'][-1, 173:176, 329:332] = 2.25
        data = {k: v[None] for k, v in s.geometry(x).items()}
        old = {name: s._select(scores[None])[1] for name, scores in s.nom.geometry(x).items()}
        for name in s.OLD-set(old):
            old[name] = old['near'].copy()
        plans, counts = s.extend(old, data)
        self.assertEqual(set(plans)-s.OLD, {'near__reveal', 'reveal__near', 'near__near_reveal',
                                            'near_reveal__near', 'both', 'spread', 'both_spread'})
        self.assertEqual(len(plans), 26)
        for name in ('near_reveal', 'reveal', 'near_reveal__near', 'reveal__near'):
            self.assertEqual(plans[name][0, 0], 14*52+27)
        for name in ('both', 'near__near_reveal', 'near__reveal'):
            self.assertEqual(plans[name][0, 0], 14*52+26)
        self.assertEqual(plans['spread'][0, 6], 14*52+27)
        self.assertEqual(plans['both_spread'][0, 6], 14*52+26)
        self.assertEqual(counts['both'], dict(invalid=142, zero=142, valid_zero=0))
        self.assertEqual(counts['spread'], dict(invalid=143, zero=143, valid_zero=0))
        old['near'][0, :2] = old['near'][0, :2][::-1]
        with self.assertRaisesRegex(ValueError, 'plan replay near'):
            s.extend(old, data)

    def test_reject_bad_slot_and_duplicate_in_archived_control(self):
        ids = np.arange(18720).reshape(12, -1)[:, :12].reshape(1, 144)
        for bad in (ids.astype(float), ids[:, 1:], np.roll(ids, 12, axis=1), ids.clip(min=1)):
            with self.assertRaisesRegex(ValueError, 'slot or duplicate'):
                s.validate({'H_2027': bad}, 1)

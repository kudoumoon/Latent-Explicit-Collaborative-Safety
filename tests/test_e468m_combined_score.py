"""Synthetic M46 panel and review comparisons. No experiment inputs."""
import unittest

import numpy as np

from experiments.E4_68M_relations import combined_score as s


def fixture():
    names = [f'{arm}_{mode}_{stage}' for arm in s.ARMS for mode in s.MODES
             for stage in s.stages(arm)]
    z = dict(ids=np.arange(162), fold=np.arange(162) % 4, valid=np.ones((162, 1560), bool),
             action=np.zeros((162, 34, 3)))
    for key in names:
        z[key] = np.zeros((162, 34), bool)
        z[key+'_risk'] = np.zeros((162, 34))
        z[key+'_pick'] = np.full((162, 34), -1)
    return z, names


class Combined(unittest.TestCase):
    def test_roster_bounds_and_validity(self):
        z, names = fixture()
        self.assertEqual(len(names), 42)
        s.predictions(z, names[::-1])
        with self.assertRaisesRegex(ValueError, 'roster'):
            s.predictions(z, names[:-1]+names[:1])
        for key, value in [('hy_mirror_low', True), ('geometry_rankone_post_risk', .2),
                           ('shifted_mirror_pre_risk', np.nan), ('hy_learned_geo_pick', -2)]:
            x = z[key].copy()
            x[0, 0] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                s.predictions({**z, key: x}, names)
        z['valid'][0, 0] = False
        z['hy_mirror_pre_pick'][0, 0] = 0
        with self.assertRaises(ValueError):
            s.predictions(z, names)

    def test_comparison_references(self):
        pairs = list(s.comparisons())
        self.assertEqual(len(pairs), len(set(pairs)))
        for key in [('hy_rankone_geo', 'hy_rankone_post'), ('hy_learned_wrong', 'hy_learned_post'),
                    ('geometry_learned_post', 'geometry_learned_pre'),
                    ('shifted_rankone_post', 'm23_shifted'),
                    ('hy_learned_post', 'hy_mirror_post')]:
            self.assertIn(key, pairs)
        self.assertTrue(all(a.split('_')[0] == b.removeprefix('m23_').split('_')[0]
                            for a, b in pairs))

    def test_overlap_preserves_both_classes(self):
        arrays = dict(ids=np.array([41]), component=np.array([8]),
                      y=np.array([[True, False, True, False]]),
                      contact=np.array([[False, True, False, False]]))
        for stage, left, right in [('pre', [0, 1, 1, 1], [1, 0, 0, 0]),
                                   ('post', [0, 0, 0, 1], [1, 0, 0, 0])]:
            arrays['hy_mirror_'+stage] = np.array([left], bool)
            arrays['hy_learned_'+stage] = np.array([right], bool)
        result = s.overlap(arrays, 'hy')
        self.assertEqual(result['fixed']['both'], [[41, 0, 1, 0, 8], [41, 3, 0, 0, 8]])
        self.assertEqual(result['fixed']['pre_only'], [[41, 1, 0, 1, 8]])
        self.assertEqual(result['broken']['pre_only'], [[41, 2, 1, 0, 8]])
        self.assertEqual(result['broken']['both'], [])

    def test_top_includes_absent_and_uncertain(self):
        arrays, _ = fixture()
        arrays.update(component=np.arange(162) % 11, y=np.zeros((162, 34), bool),
                      contact=np.zeros((162, 34), bool))
        mask = np.zeros((39, 1560), bool)
        mask[:, :104] = True
        mask[:9, 104] = True
        gap = np.where(np.broadcast_to(mask[:, None], (39, 34, 1560)), .01, np.nan)
        h, a = np.divmod(np.arange(90), 34)
        arrays['y'][h, a] = True
        gap[h, a, :52] = -.01
        gap[0, 0, 52:74] = -.01
        gap[0, 1, 90] = 0.
        gap[4, :10, :37] = 0.
        key = 'hy_learned_post'
        arrays[key+'_pick'][0, :4] = [0, 90, 90, 300]
        site = dict(masks_active=mask, component=arrays['component'][:39],
                    fold=arrays['fold'][:39], code=arrays['y'][:39].astype(int),
                    contact=arrays['contact'][:39], lower_m=gap, upper_m=gap)
        result = s.locations(arrays, site, [key])[key]
        self.assertEqual(result['top'], [1, 1, 1, 1, 86])
        self.assertEqual(result['original'], [1, 0, 0, 0, 2])

    def test_swaps_and_errors_by_component(self):
        arrays, _ = fixture()
        ids = arrays['ids']
        linked = ids < 73
        comp = np.where(linked, 8, 12)
        y = np.zeros((162, 34), bool)
        contact = np.zeros_like(y)
        pairs = []
        for first, n in [(0, 169), (73, 180)]:
            rows = [(first+k//7, first+30+k%7, 0) for k in range(43)]
            rows.extend((first+k//33, first+30, k % 33+1) for k in range(n-43))
            pairs.extend(rows)
        pairs = np.array(pairs)
        y[pairs[:, 0], pairs[:, 2]] = True
        contact[103, 0] = True
        arrays['fold'] = comp % 4
        owner = dict(ids=ids, linked=linked, component=comp, y=y, contact=contact,
                     fold=arrays['fold'])
        model = dict(ids=ids)
        for arm in s.ARMS:
            arrays['m23_'+arm] = model[arm] = y
            arrays['m23_'+arm+'_risk'] = y.astype(float)
        arrays['hy_learned_post'][73, 0] = True
        arrays['hy_learned_post'][103, 0] = True
        panels = s.cs.evaluate(arrays, owner, model)
        methods = panels['remote']['original']['methods']
        self.assertEqual(len(methods), 45)
        self.assertEqual(methods['m23_shifted']['miss'], 0)
        self.assertEqual(methods['hy_learned_post']['false_contact'], 1)
        result = s.contrasts(arrays, owner, dict(pairs=pairs, ids=ids))
        row = result['hy_learned_post__m23_hy']['result']
        self.assertEqual(row['all_original']['pairs'], 86)
        self.assertEqual(row['without8_all']['pairs'], 180)
        self.assertEqual(row['remote_original']['new_errors']['contact'], 1)
        self.assertEqual(row['f3_original']['new_errors']['danger'], 7)
        self.assertEqual(row['without8_original']['broken_pairs'], 37)


if __name__ == '__main__':
    unittest.main()

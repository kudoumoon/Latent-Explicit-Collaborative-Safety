"""Independent fixtures for C14-D. All arrays synthetic."""
import unittest

import numpy as np

from experiments.E4_67C14_relations import outcomes as o


class TestOutcomes(unittest.TestCase):
    def test_exact_actions_and_address_order(self):
        ids = np.tile((np.arange(12)[:, None]*o.CELLS+np.arange(12)).ravel(), (90, 1))
        actions = np.arange(90*34*3).reshape(90, 34, 3)
        x = dict(ids=ids.copy(), actions=actions.copy())
        plans, roster = dict(near_reveal=ids), dict(actions=actions)
        o.align(x, plans, roster)
        with self.assertRaisesRegex(ValueError, 'action alignment'):
            o.align(dict(x, actions=actions[:, ::-1]), plans, roster)
        x['ids'][0, :2] = [1, 0]
        with self.assertRaisesRegex(ValueError, 'anchor alignment'):
            o.align(x, plans, roster)

    def test_bit_packing_and_proposal_ceiling(self):
        packed = np.array([[[128, 0], [0, 1], [64, 0], [0, 0]]], np.uint8)
        role = np.array([[0, 0]+[-1]*13+[1]])
        ids = np.array([[15, 0]])
        groups, proof = o.proof_masks(packed, role, ids)
        np.testing.assert_array_equal(groups[:, 0], [[1, 0, 1, 0], [0, 1, 0, 0]])
        np.testing.assert_array_equal(proof[0], [[0, 1], [1, 0], [0, 0], [0, 0]])
        role[0, 0] = -1
        with self.assertRaisesRegex(ValueError, 'without proxy'):
            o.proof_masks(packed, role, ids)
        role[0, 0] = 0
        packed[0, 0, 1] = 1
        with self.assertRaisesRegex(ValueError, 'disjoint'):
            o.proof_masks(packed, role, ids)

    def test_global_top_k_stable_ties_and_scene_weights(self):
        proof = np.zeros((9, 3, 144), bool)
        proof[0, :, 143] = True
        proof[1, 0, 0] = True
        proof[3, :, 0] = True
        proof[6, 0, 143] = True
        block = proof.any(-1)
        block[6, 1] = True
        secondary = np.zeros_like(block)
        secondary[1] = block[1]
        roles = np.stack([proof.any(-1) & ~secondary, secondary])
        unit = np.broadcast_to(np.arange(9)[:, None], block.shape)
        scene = np.array([0, 0, 1])
        h = np.zeros_like(proof, dtype=np.float64)
        geo = h.copy()
        geo[..., -1] = 1.
        report, saved = o.capture(dict(depth=h, H=h, geo=geo), proof, roles,
                                  dict(BLOCK=block), unit, scene)
        first = report['H']['1']
        self.assertEqual(first['BLOCK']['n'], 9)
        self.assertEqual(first['BLOCK']['roles'], [3, 1])
        self.assertAlmostEqual(first['BLOCK']['macro'], .375)
        self.assertEqual(first['BLOCK']['leave'], [0., .75])
        self.assertEqual(first['vs']['geo']['gained'], 4)
        self.assertEqual(first['vs']['geo']['lost'], 4)
        self.assertEqual(first['vs']['geo']['leave'], [-.5, 0.5])
        for item in report.values():
            self.assertEqual(item['144']['BLOCK']['hits'], 8)
        np.testing.assert_array_equal(saved['first__H'][6], [144, 0, 0])
        geo[0, 0, 4] = np.nan
        with self.assertRaises(ValueError):
            o.first_hit(geo, proof)

    def test_frozen_risk_contrasts_and_alarm_threshold(self):
        shape = (2, 3, 34)
        ix = np.arange(np.prod(shape)).reshape(shape)
        y = np.zeros(shape, int)
        y[:, 0, 2] = 1
        data = dict(ix=ix, y=y, scene=np.arange(2))
        masks = dict(dynamic=y == 1, free=y == 0)
        a, b = ix[:, 0, 2], ix[:, 1, 2]
        c, d = ix[:, 0, 3], ix[:, 1, 3]
        rows = dict(within=np.column_stack([a, c]), across=np.column_stack([a, b]),
                    main=np.column_stack([a, b, c, d]))
        rect = tuple(np.array(x) for x in ([0, 1], [0, 0], [0, 0], [1, 1], [2, 2], [3, 3]))
        base = np.zeros((6, 34))
        good = np.where(y.reshape(6, 34), 2., -2.)
        report, raw = o.risk_table(dict(base=base, G=base, geo=base, H=good),
                                   data, masks, rows, rect)
        self.assertEqual(report['base']['absolute']['alarms']['free'], 202)
        self.assertEqual(report['base']['absolute']['brier'], .25)
        self.assertAlmostEqual(report['H']['absolute']['brier'], 1./(1.+np.exp(2.))**2)
        self.assertEqual(report['H']['main']['four_correct'], 2)
        self.assertEqual(report['H']['vs_geo']['leave']['primary'], [1., 1.])
        self.assertEqual(report['H']['vs_base']['free']['gain'], 202)
        self.assertEqual(report['H']['vs_G']['across']['gain'], 2)
        np.testing.assert_array_equal(raw['rate__H__within'], [1., 1.])


if __name__ == '__main__':
    unittest.main()

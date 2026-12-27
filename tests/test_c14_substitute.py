"""Synthetic C14-F diagnostics. No archived forecasts or labels."""
import json
import unittest

import numpy as np

from experiments.E4_67C14_relations import substitute as ev


class Substitute(unittest.TestCase):
    def test_controls_reuse_the_range_targets_only(self):
        c = ev.outcomes.CELLS
        ids = np.array([7, 8, 10, 11, 12, 13, c, c+1, c+2])
        valid = np.ones(9, bool)
        valid[-1] = False
        proof = np.array([1, 1, 0, 0, 0, 0, 1, 1, 0], bool)
        distance = np.array([1., 2., 1., 2., 3., 4., 7., 8., 8.])
        score = np.array([1., 2., 4., 5., 2., 1., 5., 2., 2.])
        np.testing.assert_array_equal(ev.match(ids, valid, proof, distance, score),
                                      [[0, 2, 5], [1, 3, 4]])
        # With fewer controls than targets, the raw score may prefer the unchosen target.
        valid[3:6] = False
        score[2] = score[1]
        np.testing.assert_array_equal(ev.match(ids, valid, proof, distance, score), [[0, 2, 2]])
        valid[2] = False
        self.assertEqual(ev.match(ids, valid, proof, distance, score).shape, (0, 3))
        proof[-1] = True
        with self.assertRaisesRegex(ValueError, 'unmeasured'):
            ev.match(ids, valid, proof, distance, score)

    def test_matching_ties_by_address_exposure_ties_by_slate(self):
        ids = np.array([8, 1, 3, 6, 2])
        valid = np.array([1, 1, 0, 1, 1], bool)
        proof = np.array([1, 1, 0, 0, 0], bool)
        scores = np.array([0., 0., 99., 0., 0.])
        np.testing.assert_array_equal(ev.match(ids, valid, proof, scores, scores),
                                      [[1, 4, 4], [0, 3, 3]])
        masks = np.stack([proof, ids == 8, ids == 2, ids == 6])
        result = ev.exposure(scores[None], valid[None], masks[None])
        self.assertEqual(result['target']['1']['cells'], 1)
        self.assertEqual(result['proof']['4'], dict(cells=2, actions=1))

    def test_same_free_action_can_have_different_source_masks(self):
        rows = dict(within=np.array([[0, 2], [1, 2]]), across=np.array([[1, 35]]),
                    main=np.array([[1, 35, 2, 36]]))
        cases, owner, panels, links = ev.layout(np.array([0, 1]), np.array([1]), rows)
        h = np.zeros((2, 34, 3))
        alt = h.copy()
        alt[0, 2] = [4., 6., 8.]
        alt[1] = 99.
        x = dict(ranks=dict(H=h, shift=alt), original=h.max(-1),
                 subset=lambda score, idx: score.max(-1))
        chosen = np.stack([np.eye(3, dtype=bool), np.roll(np.eye(3, dtype=bool), -1, axis=0)])
        local = ev.substitute(x, cases, owner, chosen, 'shift')
        np.testing.assert_array_equal(local[-2:], [[4., 6., 8.], [6., 8., 4.]])
        within = ev.contrast(x['original'], local, panels['within'], links['within'])
        np.testing.assert_array_equal(within['target_drop'], [4., 6.])
        main = ev.contrast(x['original'], local, panels['main'], links['main'])
        self.assertEqual(main['target_drop'][0], 6.)
        self.assertEqual(main['target_free_drop'][0], -6.)
        self.assertEqual(main['vs_range'][0], -2.)
        cases[-1, 1] = 35
        with self.assertRaisesRegex(ValueError, 'history mixing'):
            ev.substitute(x, cases, owner, chosen, 'shift')

    def test_frozen_nonlinear_pool_and_unmatched_denominators(self):
        # One BLOCK in each of 30 triads. Only ten have a nominated proof.
        ix = np.arange(3060).reshape(30, 3, 34)
        scene = np.arange(30) % 22
        y = np.zeros_like(ix)
        y[:, 0, 2] = 1
        data = dict(ix=ix, scene=scene, y=y)
        masks = dict(dynamic=y == 1, free=y == 0)
        a, b, c, d = (ix[:, i, j] for i, j in [(0, 2), (1, 2), (0, 3), (1, 3)])
        rows = dict(within=np.column_stack([a, c]), across=np.column_stack([a, b]),
                    main=np.column_stack([a, b, c, d]))
        rect = (np.arange(30), *(np.full(30, i) for i in (0, 0, 1, 2, 3)))
        block = y.reshape(90, 34) == 1
        unit = np.broadcast_to(np.arange(90)[:, None], block.shape)
        use = dict(BLOCK=block, matched=block)
        available = block.copy()
        available[60:] = False
        roles = np.stack((available, np.zeros_like(block)))
        proof = np.zeros((90, 34, 144), bool)
        proof[:30:3, 2, 0] = True
        ids = (np.arange(12)[:, None]*ev.outcomes.CELLS+np.arange(12)).ravel()
        x = dict(ids=np.tile(ids, (90, 1)), valid=np.ones((90, 144), bool),
                 xyz=np.zeros((90, 144, 3)), actions=np.zeros((90, 34, 3)),
                 base=np.zeros((90, 34, 1)), mu=np.zeros(8), varying=np.ones(8), scale=1.,
                 w=np.r_[0., 0., 1., np.zeros(7)])
        x['xyz'][:, :, 0] = np.arange(144)+1
        h = np.full(proof.shape, -2.)
        h[::3, 2, 0] = 1.
        h[::3, 2, 2] = -1.5
        alt = h.copy()
        alt[::3, 2, :3] = [-3., 2., 0.]
        alt[::3, 3, 0] = 0.
        x['ranks'] = dict.fromkeys(ev.replay.NAMES, h)
        x['ranks']['shift'] = alt
        x['risk'] = lambda score: ev.replay.risk(x, score)
        x['subset'] = lambda score, idx: ev.replay.subset(x, score, idx)
        x['original'] = x['risk'](h)
        summary, saved = ev.evaluate(x, data, masks, rows, rect, roles, proof, unit, use)
        json.dumps(summary, allow_nan=False)
        pop = summary['population']['BLOCK']
        self.assertEqual([pop[k]['n'] for k in ('all', 'available', 'proposed', 'supported')],
                         [30, 20, 10, 10])
        self.assertEqual(summary['balance']['matched']['paired'], 10)
        self.assertEqual(summary['balance']['matched']['score']['H_logit']['mae'], 2.5)
        raw = summary['balance']['BLOCK']['source_drop']['shift']
        self.assertEqual(raw['target'], dict(mean=4., mean_abs=4.))
        self.assertEqual(raw['range'], dict(mean=-4., mean_abs=4.))
        local = summary['local']['shift']
        self.assertEqual(local['BLOCK']['all']['signs']['vs_range'],
                         dict(plus=10, minus=0, tie=20))
        self.assertEqual(local['BLOCK']['supported']['mean']['vs_range'], 3.5)
        self.assertEqual(local['BLOCK']['supported']['mean']['vs_score'], 2.5)
        self.assertEqual(local['main']['all']['counts']['target_off'], 10)
        self.assertEqual(local['main']['all']['counts']['target_free_on'], 10)
        self.assertEqual(local['within']['all']['counts']['target_loss'], 10)
        self.assertEqual(local['across']['all']['counts']['target_loss'], 10)
        self.assertEqual(summary['all_cells']['shift']['absolute']['alarms']['dynamic'], 30)
        np.testing.assert_array_equal(saved['local__shift'][0], [-1.5, 2., 1.])
        np.testing.assert_array_equal(saved['local__shift'][10:], np.vstack([
            np.ones((20, 3)), np.tile([0., -2., -2.], (10, 1)), np.full((20, 3), -2.)]))
        self.assertEqual(ev.stats({}, None, None, np.zeros(4, bool)), dict(n=0))

    def test_scene_balance_and_zero_boundary(self):
        z = np.array([[1.], [3.], [0.], [-1.]])
        changes = np.stack([np.zeros_like(z), z, z])
        values = ev.effects(z, changes, None)
        r = ev.stats(values, np.array([0, 0, 1, 3]), np.array([0, 1]), np.ones(4, bool))
        self.assertEqual(r['macro']['vs_score'], 0.)
        self.assertEqual(r['leave']['vs_range'], [-1., 1.])
        self.assertEqual(r['counts']['target_on'], 1)
        self.assertEqual(r['counts']['target_off'], 0)


if __name__ == '__main__':
    unittest.main()

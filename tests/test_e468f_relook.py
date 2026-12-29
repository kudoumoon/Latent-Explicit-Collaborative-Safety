import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from experiments.E4_68F_relations import relook as r


class TestRelook(unittest.TestCase):
    def test_plane_and_sweep_respect_pitch_stop_and_crossing(self):
        actions = np.array([[0, .6, .8], [1., 0., 0.], [0., 0., 0.]])
        rays = np.array([[.05, .3, .4], [0., 1.2, 1.6], [0., .8, -.6]])
        basis = r.motion_basis(actions)
        distance = r.swept_distance(rays @ basis, actions @ basis)
        np.testing.assert_allclose(distance[0], [.05, 1., 0.], atol=1e-14)
        self.assertAlmostEqual(distance[2, 0], np.hypot(.05, .5))
        approach = r.swept_distance(rays @ basis, actions @ basis, -2*rays @ basis)
        self.assertAlmostEqual(approach[2, 0], 0.)
        for malformed in (np.eye(3), np.zeros((4, 3))):
            with self.assertRaises(ValueError):
                r.motion_basis(malformed)

    def test_strict_ray_evidence_and_no_inference_from_absence(self):
        old = np.ones((12, 12))
        later = old.copy() + .05
        for value, state in [(0., 'missing'), (.7, 'mixed'), (1.02, 'mixed'), (1.05, 'passed')]:
            later[2, 2] = value
            result = r.response(old, later)
            self.assertTrue(result[state][0, 0])
            np.testing.assert_array_equal(sum(result.values()), np.ones((10, 10)))
        self.assertTrue(r.response(old, old-.05)['nearer'].all())
        self.assertTrue(r.response(old, old+.02)['similar'].all())
        ray = np.broadcast_to([1., 0.], (12, 12, 2))
        tile = np.stack([old, old*1.05, old*1.5])
        z = r.review(tile, ray, np.array([[1., 0.], [0., 1.], [1.6, 0.]]))
        np.testing.assert_array_equal(z['36_48_passed'], [100, 0, 100])
        np.testing.assert_array_equal(z['36_48_border'], [44, 0, 44])
        np.testing.assert_array_equal(z['extra48'], [0, 0, 143])
        tile[0] = 0.
        self.assertFalse(r.review(tile, ray, np.array([[1., 0.]]))['36_48_passed'].any())
        hit = r.projected(np.array([.2, 0., .198]), np.tile([1., 0.], (3, 1)), np.zeros((1, 2)))
        np.testing.assert_array_equal(hit, [[False, False, True]])

    def test_reader_only_fetches_complement(self):
        calls = []

        class Field:
            shape = (49, 360, 624)

            def __init__(self, mask):
                self.mask = mask
                self.dtype = np.dtype(bool) if mask else np.dtype(float)

            def __getitem__(self, index):
                t, y, x = np.broadcast_arrays(*index)
                addresses = (t*360+y)*624+x
                if not self.mask:
                    calls.append(addresses)
                return np.ones_like(t, bool) if self.mask else 1.+addresses

        with patch.object(r.np, 'load', side_effect=[Field(False), Field(True)]):
            centers, buy = r.reader(Path('no-files'))
            tile = buy(53)
        self.assertEqual([m.shape for m in calls], [(3, 1560), (3, 143)])
        self.assertFalse(np.intersect1d(*calls).size)
        np.testing.assert_array_equal(tile[:, 6, 6], centers[:, 53])
        expected = (r.FRAMES[:, None, None]*360+np.arange(12, 24)[None, :, None])*624
        np.testing.assert_array_equal(tile, expected+np.arange(12, 24)+1)

    def test_feedback_changes_rank_without_copying_decisions(self):
        score = np.array([[0., .9, 0.], [0., 0., .8]])
        scores = dict(feedback=score, risk_site=score)
        seen = np.array([1, 0])
        self.assertEqual(r.choose('feedback', scores, [0], seen, []), (2, 1))
        self.assertEqual(r.choose('risk_site', scores, [0], seen, []), (1, 0))

    def test_reuse_respects_patch_frame_and_independent_candidate_evidence(self):
        fields = {name+'_'+suffix: np.zeros((0, 5 if name == 'future' else 4), dtype=int)
                  for name in ('source', 'future', 'static') for suffix in ('center', 'noncenter')}
        fields.update(source_center=np.array([[0, 0, 48, 1]]),
                      source_noncenter=np.array([[0, 0, 36, 1], [0, 1, 47, 1]]),
                      future_noncenter=np.array([[0, 1, 48, 2, 1], [0, 1, 48, 3, 0]]))
        targets = r.annotations(fields)
        counts = r.review(np.ones((3, 12, 12)), np.zeros((12, 12, 2)), np.zeros((2, 2)))
        rows = [dict(h=0, d=0, trigger=0, patch=i, center36=0, center42=0, center48=0,
                     **{key: int(a[0]) for key, a in counts.items()}) for i in range(4)]
        first = r.score_action(rows, targets)
        second = r.score_action([dict(t, d=1) for t in rows], targets)
        self.assertEqual((first['source_trigger'], first['source_added'], second['source_shared']),
                         (1, 0, 0))
        self.assertEqual((first['sync_shared'], second['sync_added'], second['sync_trigger'],
                          second['clear_with_sync']), (0, 1, 0, 1))

    def test_purchases_are_disjoint_per_method_and_recompute_all_actions(self):
        end = np.array([[1., 0., .3], [0., 0., 1.], [0., 0., 0.]])
        center = np.ones((3, 1560))
        addresses = []

        def buy(i):
            addresses.append(i)
            return np.ones((3, 12, 12))

        k = np.array([[319., 0., 311.5], [0., 319., 179.5], [0., 0., 1.]])
        initial, results = r.purchases(center, k, end, np.array([.5, .25, .01]),
                                       np.zeros((3, 1560)), buy, np.arange(4))
        self.assertEqual(initial.shape, (3, 3))
        self.assertEqual(len(addresses), len(r.METHODS)*4)
        for tasks in results.values():
            self.assertEqual(len({p for p, _, _ in tasks}), 4)
            for _, _, reply in tasks:
                self.assertTrue(all(len(v) == 3 for v in reply.values()))

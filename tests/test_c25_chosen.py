import json
import unittest

import numpy as np

from experiments.E4_67C25_response import chosen as review


class Chosen(unittest.TestCase):
    def setUp(self):
        self.shape = (2, 2, 3)
        self.base = np.full(self.shape, 'PASS', dtype='<U7')
        self.z = np.broadcast_to(np.arange(9)/10, self.shape+(9,)).copy()
        self.c = np.zeros(self.shape+(9, 9))
        self.c[..., 8, 3] = .95
        self.c[..., 4, 2] = .75
        self.model = dict(risk=np.full(self.shape, .8), chance=self.z, conditional=self.c,
                          after=np.full_like(self.z, .6))
        self.a = dict(base=self.base, ids=np.arange(36).reshape(2, 2, 9),
                      low=np.zeros((2, 2, 9, 3)), RGB=np.zeros((2, 2, 9)))

    def test_single_length_and_stop(self):
        self.base[0, 0, 2] = 'REJECT'
        self.base[1, 1, 0] = 'UNKNOWN'
        counts = np.zeros((2, 2, 9, 3), int)
        counts[0, 0, 8, 1:] = 45
        counts[1, 0, 3, 2] = 23
        calls = []

        def read(i, s, pos, j):
            calls.append(list(zip(i, s, pos, j, strict=True)))
            return counts[i, s, pos, j]

        trace = review.replay(self.base, *review.schedule(self.z, self.c), read)
        self.assertEqual(list(map(len, calls)), [11, 10])
        self.assertNotIn((0, 0, 8, 2), calls[0])
        self.assertNotIn((0, 0, 3, 1), calls[1])
        self.assertEqual(trace['points'][:, 0, 0].tolist(), [[0, 45, -1], [0, -1, -1]])
        self.assertEqual(trace['verdict'][1, 0, 0].tolist(), ['PASS', 'REJECT', 'REJECT'])
        self.assertEqual(trace['verdict'][:, 1, 0, 2].tolist(), ['PASS', 'REJECT'])
        self.assertEqual(trace['verdict'][1, 1, 1, 0], 'UNKNOWN')
        self.assertEqual(self.base[0, 0, 1], 'PASS')

    def test_invalid_and_unknown_replies_do_not_become_misses(self):
        plan, keep = review.schedule(self.z, self.c)
        for value in (-1, 1025, .0, False):
            with self.assertRaisesRegex(ValueError, 'physical reply'):
                review.replay(self.base, plan, keep, lambda i, *_: np.full(i.shape, value))
        with self.assertRaisesRegex(ValueError, 'physical reply'):
            review.replay(self.base, plan, keep, lambda i, *_: np.zeros((len(i), 3), int))
        keep[..., 3] = False
        with self.assertRaisesRegex(ValueError, 'unretained'):
            review.replay(self.base, plan, keep, self.fail)
        plan[1] = plan[0]
        with self.assertRaisesRegex(ValueError, 'invalid'):
            review.replay(self.base, plan, keep, self.fail)

    def test_fixed_center_and_adapted_geometry(self):
        self.a['RGB'][0, 0, 8] = 3
        self.a['low'][0, 0, [1, 8], 2] = [5, 4]
        controls = review.simple(self.a)
        fixed = review.schedule(controls['fixed'])[0]
        self.assertTrue((fixed[0] == 4).all() and (fixed[1] == 1).all())
        self.assertEqual(controls['geometry'][0, 0].argmax(-1).tolist(), [4, 4, 1])
        self.assertEqual(controls['C16_RGB'][0, 0].argmax(-1).tolist(), [8, 8, 1])
        plans = review.policies(self.a, {'early': self.model})
        center = plans['early_center_plan']
        self.assertTrue((center[0] == 4).all() and (center[1] == 2).all())
        self.assertTrue((plans['early_center_static_plan'][1] == 8).all())
        np.testing.assert_array_equal(plans['early_plan'][0], plans['early_static_plan'][0])

    def test_complement_and_top_four_distinct(self):
        top = review.retain(self.z)
        retained = review.retain(self.z, self.c)
        self.assertTrue((retained.sum(-1) == 4).all())
        self.assertTrue(retained[..., 3].all() and not top[..., 3].any())
        complete = review.schedule(self.z, self.c)[0]
        np.testing.assert_array_equal(review.schedule(self.z, self.c, retained)[0], complete)
        self.assertTrue((review.schedule(self.z, self.c, top)[0][1] != 3).all())

    def test_equal_action_weight_and_common_first_miss(self):
        proof = np.ones_like(self.z, bool)
        proof[0, 0, 0, 4] = False
        proof[0, 1, 0] = False
        labels = np.where(proof.any(-1), 'PENETRATION', 'CONTACT')
        stats = review.off_policy(self.model, proof, labels, self.base)
        self.assertEqual(stats['all']['actions'], 2)
        self.assertEqual(stats['all']['misses'], 10)
        self.assertEqual(stats['all']['static'], .5)
        self.assertAlmostEqual(stats['all']['risk_brier_before'], (.04+.64)/2)
        self.assertAlmostEqual(stats['all']['risk_brier_after'], (.16+.36)/2)
        proof[0, 0, 0, 8] = False
        center = review.off_policy(self.model, proof, labels, self.base, center=True)
        self.assertEqual(center['danger']['gain'], 1.)
        self.assertEqual(center['danger']['misses'], 1)
        self.assertEqual(center['danger']['loss'], 0.)
        gain = center['examples']['gain']
        self.assertEqual((gain['first'], gain['static_second'], gain['updated_second']), (4, 8, 2))

    def test_read_trace_and_two_axes(self):
        shape = (7, 2, 3)
        obs = dict(base=np.full(shape, 'PASS'), ids=np.arange(7*18).reshape(7, 2, 9))
        model = {k: np.repeat(v[:1], 7, axis=0) for k, v in self.model.items()}
        model['risk'][0, 1, 1] = .4
        model['after'][0, 1, 1, 8] = .2
        points = np.zeros(shape+(9,), int)
        points[0, 1, 1:, 3] = 9
        truth = np.where(points.any(-1), 'PENETRATION', 'FREE')
        plans = review.schedule(model['chance'], model['conditional'])
        trace = review.replay(obs['base'], *plans, lambda i, s, pos, j: points[i, s, j, pos])
        records = review.examples(obs, truth, np.arange(7), model, trace)
        self.assertEqual(records['same_history']['failure'][1]['side'], 0)
        self.assertEqual(records['same_action']['failure'][1]['history'], 1)
        case = records['no_alarm_saved']
        self.assertEqual(case['steps'][0]['risk_after'], .2)
        self.assertEqual(case['steps'][1]['points'], 9)
        self.assertEqual(case['steps'][1]['tile'], 12)
        self.assertEqual(case['final'], 'REJECT')
        json.dumps(records, allow_nan=False)

    def test_constant_boundary_is_undefined_without_clipping(self):
        proof = np.ones_like(self.z, bool)
        proof[0, 0, 0, 4] = False
        self.model['risk'][0, 0, 0] = 1.
        truth = np.full(self.shape, 'PENETRATION')
        out = review.constant_center(self.model, proof, truth, self.base, np.arange(2))
        self.assertEqual(out['all']['undefined'], [[0, 0, 0]])
        self.assertEqual(out['training'][0]['q'], 1.)
        self.assertIsNone(out['all']['constant'])
        self.assertIsNone(out['normal']['before'])
        json.dumps(out, allow_nan=False)

    def test_controller_and_counterfactual_counts(self):
        proof = np.zeros_like(self.z, bool)
        proof[0, 0, :, 3] = True
        proof[1, 1, :, 8] = True
        self.base[1, 1] = 'REJECT'
        danger = proof.any(-1)
        truth = np.where(danger, 'PENETRATION', 'FREE')
        plan, keep = review.schedule(self.z, self.c)
        trace = review.replay(self.base, plan, keep, lambda i, s, p, j: proof[i, s, j, p].astype(int))
        stats = review.comparisons(trace, keep, plan, trace, self.base, truth,
                                   proof, self.model['risk'])
        self.assertEqual(stats['1']['reads'], 9)
        self.assertEqual(stats['2']['reads'], 18)
        self.assertEqual(stats['2']['step_fixed'], 3)
        self.assertEqual(stats['2']['offline_covered'], 6)
        quality = review.witness_quality(self.model, proof, danger, trace)
        self.assertEqual(quality['all_sites']['n'], 54)
        self.assertEqual(quality['first']['n'], 6)
        self.assertEqual(quality['paid_first']['n'], 3)
        self.assertEqual(quality['paid_first']['hits'], 0)
        update = review.changed_risk(self.model, trace, truth)
        self.assertEqual(update['danger']['down'], 3)
        self.assertEqual(update['normal']['down'], 6)
        self.assertEqual(update['all']['n'], 9)
        json.dumps([stats, quality, update], allow_nan=False)

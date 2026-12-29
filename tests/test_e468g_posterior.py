import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from experiments.E4_68G_relations import posterior as p


class TestPosterior(unittest.TestCase):
    def test_expected_brier_reduction_by_enumeration(self):
        prior = np.array([.5, .3])
        like = np.array([[[.7, .1, .1, .1], [.1, .3, .4, .2]],
                         [[.2, .3, .4, .1], [.2, .3, .4, .1]]])
        reduction = np.zeros(2)
        for code in range(4):
            posterior = p.update(prior, like, np.full(2, code))
            for y in (0, 1):
                joint = (prior if y else 1.-prior) * like[:, y, code]
                reduction += joint * ((prior-y)**2 - (posterior-y)**2)
        np.testing.assert_allclose(p.expected(prior, like[:, None])[:, 0], reduction, atol=1.e-15)
        self.assertAlmostEqual(p.update(prior, like, np.array([0, 3]))[0], .125)
        self.assertAlmostEqual(p.update(prior, like[:, ::-1], np.array([0, 3]))[0], .875)
        self.assertEqual(p.expected(prior, like[:, None])[1, 0], 0.)

    def test_impossible_reply_fails_and_zero_mass_is_omitted_only_in_expectation(self):
        prior = np.array([.5])
        like = np.array([[[1., 0., 0., 0.], [0., 1., 0., 0.]]])
        self.assertEqual(p.expected(prior, like[:, None])[0, 0], .25)
        with self.assertRaisesRegex(ValueError, 'zero predicted mass'):
            p.update(prior, like, np.array([2]))

    def test_shared_marginal_priority_and_precommitment(self):
        # Both candidates benefit from patch 2. Patch 1 has no new marginal support.
        delta = np.array([[.15, .05, .12, 0., 0.], [0., .05, .12, .14, 0.]])
        chosen, triggers, use = p.plan(delta, delta)
        self.assertEqual(chosen, [2, 0, 3, 1])
        self.assertEqual(triggers[:3], [0, 0, 1])
        np.testing.assert_array_equal(use, [1, 2])
        np.testing.assert_array_equal(p.plan(delta, np.ones_like(delta))[2], [0, 0])

    def test_prepaid_only_and_reply_cannot_change_ticket_choice(self):
        rng = np.random.default_rng(681)
        end = rng.normal(size=(34, 3))
        end[:, 1] = 0.
        k = np.array([[319., 0., 311.5], [0., 319., 179.5], [0., 0., 1.]])
        center = np.ones((3, 1560))
        risk = rng.random(34)
        like = rng.dirichlet(np.ones(4), size=(34, 1560, 2))

        def run(depth):
            addresses = []

            def buy(i):
                addresses.append(i)
                tile = np.full((3, 12, 12), depth)
                tile[:, 6, 6] = center[:, i]
                return tile

            rows = p.purchase(0, center, k, end, buy, risk, like)
            self.assertEqual(len(addresses), 8)
            self.assertEqual(len(rows), 8*34)
            for start in (0, 4):
                self.assertEqual(len(set(addresses[start:start+4])), 4)
            return [(r['patch'], r['trigger'], r['use']) for r in rows]

        self.assertEqual(run(.05), run(3.))

    def test_single_response_scoring_keeps_harmful_changes_and_contact(self):
        prior = np.array([.3, .7, .4, .1])
        observed = np.array([.5, .4, .6, .8])
        y = np.array([1, 1, 0, 0], bool)
        contact = np.array([0, 0, 0, 1], bool)
        stats = p.outcomes(observed, prior, y, contact)
        self.assertEqual((stats['recovered'], stats['new_miss']), (1, 1))
        self.assertEqual((stats['false_free'], stats['false_contact']), (1, 1))
        self.assertGreater(stats['brier_change'], 0.)

    def test_synthetic_receipts_end_to_end(self):
        # Four synthetic addresses. No observations, private scoring assets or trained files.
        shape = (39, 34, 4)
        risk = np.full(shape[:2], .25)
        like = np.full((*shape, 2, 4), .25)
        like[:, :, 0, 0] = [.125, .375, .25, .25]
        like[:, :, 0, 1] = [.375, .125, .25, .25]
        counts = p.f.review(np.zeros((3, 12, 12)), np.ones((12, 12, 2)), np.zeros((34, 2)))
        zero = dict.fromkeys([*counts, 'center36', 'center42', 'center48', 'hit', 'refute'], 0)
        rows = [dict(h=h, d=d, method=m, patch=j, rank=j+1, trigger=0, expected=.01,
                     response=0, use=int(j == 0), **zero) for m in p.METHODS
                for h, j, d in np.ndindex(39, 4, 34)]
        estimated = p.readings(rows, risk, like)
        self.assertTrue(all(r['posterior'] == .5 for r in estimated))
        y, contact = np.zeros(shape[:2], bool), np.zeros(shape[:2], bool)
        y.ravel()[:345], contact.ravel()[-4:] = True, True
        target = {k+'_'+s: np.empty((0, 5 if k == 'future' else 4), int)
                  for s in ('center', 'noncenter') for k in ('source', 'static', 'future')}
        with tempfile.TemporaryDirectory() as folder, patch.object(p, 'private_csv'):
            out = Path(folder)
            np.savez(out/'score.npz', **target, y=y, contact=contact)
            np.savez(out/'bank.npz', center=np.zeros_like(y), hit=np.zeros(shape, bool),
                     refute=np.zeros(shape, bool))
            result = p.score(rows, estimated, out/'score.npz', out/'bank.npz', out)
            json.dumps(result, allow_nan=False)
        first = result['value']['first']
        self.assertEqual(first['trigger']['n'], 39)
        self.assertEqual(first['updates']['prior']['missed'], 345)
        self.assertEqual(first['updates']['posterior']['false_contact'], 4)
        self.assertEqual(len(first['updates']['posterior']['parents']), 13)
        self.assertEqual(result['geometry']['coverage']['FREE']['n'], 977)

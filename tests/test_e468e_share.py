import csv
import itertools
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from experiments.E4_68E_foresight import share as s
from experiments.E4_68E_foresight import share_net as net


class ShareTest(unittest.TestCase):
    def setUp(self):
        self.ids = np.array([[12, 390, -1], [12, 15, 390], [16, 12, 18], [21, 22, -1]])
        self.proof = np.array([[1, 1, 0], [0, 1, 0], [1, 1, 0], [1, 0, 0]], bool)

    def test_only_bought_site_replies_and_no_broadcast(self):
        buy = s.tile_response(self.ids, self.proof)
        rows, replies = buy(12)
        np.testing.assert_array_equal(rows, [0, 1, 2])
        np.testing.assert_array_equal(replies, [True, False, True])
        with self.assertRaisesRegex(ValueError, 'repeated'):
            buy(12)
        with self.assertRaisesRegex(ValueError, 'invalid'):
            buy(-1)
        with self.assertRaisesRegex(ValueError, 'absent'):
            buy(11)
        with self.assertRaisesRegex(ValueError, 'owner'):
            buy(390, 2)
        other = s.tile_response(self.ids, ~self.proof)
        np.testing.assert_array_equal(other(12)[1], ~replies)

    def test_unpaid_labels_cannot_change_acquisition_and_nonhit_stays_live(self):
        votes = np.array([[6., 9., 0.], [4., 5., 0.], [6., 2., 0.], [4., 3., 0.]])
        # At 12 actions 0,2 are witnessed. Only the uncovered action 1 still
        # votes for 15. Changing all other unknown labels cannot affect these two picks.
        altered = self.proof.copy()
        changed = (self.ids != 12) & (self.ids != 15) & (self.ids >= 0)
        altered[changed] = ~altered[changed]
        for proof in (self.proof, altered):
            step, _, log = s.replay(self.ids, s.tile_response(self.ids, proof),
                                    'shared', votes, budget=2)
            np.testing.assert_array_equal(step, [1, 2, 1, 0])
            self.assertEqual([e[0] for e in log], [12, 15])
        _, _, log = s.replay(self.ids, s.tile_response(self.ids, self.proof),
                             'sharedStatic', votes, budget=2)
        self.assertEqual([e[0] for e in log], [12, 390])

    def test_fixed_queue_deduplicates_and_controls_use_the_same_tickets(self):
        logits = np.array([[3, 2, 0], [3, 1, 2], [2, 5, 1], [3, 1, 0]])
        plan = s.fixed_plan(self.ids, np.array([.7, .9, .8, .2]), logits, 3)
        self.assertEqual(plan, [(12, (1, 1)), (21, (3, 1)), (390, (1, 2))])
        a, b = [s.replay(self.ids, s.tile_response(self.ids, self.proof),
                         arm, plan=plan, budget=3) for arm in ('Hsingle', 'Hreuse')]
        self.assertEqual([t[0] for t in a[2]], [t[0] for t in b[2]])
        np.testing.assert_array_equal(a[0], [0, 0, 0, 2])
        np.testing.assert_array_equal(b[0], [1, 0, 1, 2])
        self.assertEqual(b[2][2][-1], '')

    def test_exhausted_candidates_do_not_fabricate_further_reads(self):
        ids = np.array([[2, 5], [2, 6]])
        proof = np.array([[True, False], [True, False]])
        with self.assertRaisesRegex(ValueError, 'exhausted'):
            s.replay(ids, s.tile_response(ids, proof), 'shared', np.ones_like(ids), budget=2)

    def test_counts_separate_histories_and_exclude_padding(self):
        index = torch.tensor([[[1, 2], [1, 0]], [[1, 0], [0, 0]]])
        mask = index > 0
        logits = torch.zeros(index.shape, dtype=torch.double, requires_grad=True)
        estimate = net.counts(logits.sigmoid(), index, mask, 3)
        torch.testing.assert_close(estimate, torch.tensor([[0., 1., .5], [0., .5, 0.]],
                                                          dtype=torch.double))
        proof = torch.zeros_like(mask)
        proof[0, 0, 0] = True
        total, stats = net.objective(logits, proof, mask, index, 3, True)
        self.assertAlmostEqual(stats[1].item(), np.log(1.5))
        total.backward()
        self.assertTrue(torch.isfinite(logits.grad).all())
        self.assertEqual(logits.grad[~mask].abs().sum(), 0)
        empty, values = net.objective(logits, ~mask & mask, mask, index, 3, True)
        self.assertTrue(torch.isfinite(empty))
        self.assertEqual(values[1], 0)

    def test_value_model_geometry_and_order(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(99)
            ids = torch.as_tensor(self.ids[None])
            _, index = torch.unique(ids, return_inverse=True)
            h = torch.randn(1, index.max().item()+1, 2, 8, dtype=torch.double)
            x = dict(index=index, mask=ids >= 0,
                     geo=torch.randn(*ids.shape, 96, dtype=torch.double),
                     segment=torch.rand(*ids.shape, 4, dtype=torch.double),
                     moves=torch.randn(*ids.shape[:2], 2, dtype=torch.double))
            for mode in net.FITS:
                model = net.ValueReader(mode, channels=8, width=6).double()
                result = model(h, **x)
                if mode == 'sharedGeo':
                    torch.testing.assert_close(result, model(h*2, **x))
                else:
                    self.assertFalse(torch.equal(result, model(h*2, **x)))
                reverse = {k: v.flip(1) for k, v in x.items()}
                torch.testing.assert_close(result, model(h, **reverse).flip(1))
                loss, _ = net.objective(result, torch.as_tensor(self.proof[None]), x['mask'],
                                        index, h.shape[1], mode != 'local')
                loss.backward()
                self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters()))

    def test_oracle_matches_brute_force(self):
        rng = np.random.default_rng(29)
        ids = np.tile(np.arange(8), (11, 1))
        for _ in range(10):
            support = rng.random(ids.shape) < .2
            oracle = s.optimal(ids, support)
            for cap in s.BUDGETS:
                best = max(support[:, sites].any(1).sum()
                           for sites in itertools.combinations(range(8), cap))
                self.assertEqual(oracle[cap]['hits'], best)
                sites = oracle[cap]['addresses']
                self.assertLessEqual(len(sites), cap)
                self.assertEqual(support[:, sites].any(1).sum(), best)
        self.assertEqual(s.optimal(ids, np.zeros_like(ids, bool))[4]['hits'], 0)

    def test_synthetic_ledger_round_trip(self):
        active = np.tile(s.native.USE, (23, 1))
        ids = np.where(active[..., None], np.arange(8), -1)
        labels = np.full(active.shape, 'FREE', dtype='U7')
        labels.T[active.T] = ['BLOCK']*139+['CONTACT']*3+['FREE']*617
        proof = np.zeros_like(ids, bool)
        proof[..., 0].T[active.T] = [True]*105+[False]*654
        y = dict(labels=labels, proof=proof, witness=proof.any(2))
        angle = np.arange(34)*.1
        m = np.stack((np.sin(angle), np.cos(angle)), -1)
        m[1] = 0.
        x = dict(ids=ids, mask=ids >= 0, group=np.arange(23) % 11, mass=np.ones_like(ids),
                 moves=np.tile(m, (23, 1, 1)), slots=np.full(23, 3))
        for seed in s.c3.SEEDS:
            for arm in s.READERS:
                x['logit_'+arm+str(seed)] = np.zeros_like(ids, float)
            for name in s.FROZEN:
                key = name+str(seed)
                x['order_'+key] = np.where(active[..., None], np.arange(4), -1)
                p = np.where(active, .25, np.nan)
                x['risk_'+key] = p
                x['queue_'+key] = s.c3.layer.schedule(p[..., None])[0][..., 0]
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            summary = s.score(out, x, y)
            json.dumps(summary, sort_keys=True, allow_nan=False)
            for seed in s.c3.SEEDS:
                r = summary['results'][seed]
                self.assertEqual(r['old_queue']['H']['paid'], 23)
                self.assertEqual(r['old_queue']['H']['reuse_hits'], 105)
                for name, row in r['budgets'][4].items():
                    self.assertEqual(row['paid'], 92)
                    self.assertEqual(row['hits'], 23 if name.endswith('single') else 105)
            with (out/'share_reads.csv').open() as f:
                read = list(csv.DictReader(f))
            paid = {(r['seed'], r['arm'], r['history'], r['address']) for r in read}
            self.assertEqual(len(read), len(paid))
            self.assertEqual(len(paid), 3*len(s.ARMS)*23*8)
            with (out/'share_actions.csv').open() as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 3*759)
            self.assertEqual(sum(r['proof_ids'] == '0' for r in rows), 3*105)

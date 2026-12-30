"""Synthetic CPU checks for the private G9 post-seal scorer."""
from contextlib import nullcontext
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import torch

from experiments.E4_68G_relations import surface_swap as swap
from experiments.E4_68G_relations.surface import Surface, View, warning


def cohort():
    """Artificial directions with independently specified intervention and ALT totals."""
    action = np.zeros((*swap.SHAPE, 3))
    action[:, 2::2, 0] = np.arange(1, 17)
    action[:, 3::2, 0] = -np.arange(1, 17)
    y = np.zeros(swap.SHAPE, bool)
    contact = np.zeros_like(y)
    cases = []
    x = np.ones(swap.f.N)
    for g in range(13):
        h = 3*g
        varying = ([0, 1] if g < 7 else []) + ([2, 4, 6] if g < 5 else [2, 4])
        y[h, varying] = True
        for k in (h+1, h+2):
            for d in varying:
                masks = dict(true=np.array([1]), shifted=np.array([781]))
                if (h, k, d) != (0, 1, 2):
                    masks.update(matched=np.array([1]), clear=np.array([2]))
                stable = [] if d < 2 else [d+1]
                cases.append((g, h, k, d, stable, masks, x, x, x))
    # 31 changing ALT directions and 59 unanimous ALT contrasts x 3 histories.
    pairs = [(3*g, d) for g in range(13) for d in range(8, 34, 2)]
    for h, d in pairs[:59]:
        y[h:h+3, d] = True
    for h, d in pairs[59:79]:
        y[h:h+3, d:d+2] = True
    y[-3:, 0] = True
    contact[[8, 11, 14, 17], 1] = True
    return action, y, contact, cases


class TestSurfaceSwap(unittest.TestCase):
    def setUp(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(781)
            b, n = 2, 8
            self.net = Surface('surface', channels=6, width=3).eval()
            self.image = torch.randn(b, 5, n, 6)
            plane = torch.diag(torch.tensor([1., 0., 1.])).repeat(b, 1, 1)
            self.obs = View(torch.randn(b, 5, n, 3)*.2, torch.ones(b, 5, n, dtype=torch.bool),
                            plane, torch.randn(1, 4, 3).repeat(b, 1, 1)@plane,
                            torch.randn(b, 4))
            i = torch.randint(n, (b, 5, n, 4), dtype=torch.int32)
            i[..., 3] = -1
            self.edges = (i, (i >= 0)*torch.rand(i.shape)*.25)

    @torch.no_grad()
    def test_two_way_raw_and_knots_are_separate_and_keep_geometry(self):
        m = swap.predict(self.net, self.obs, self.image, self.edges)
        _, _, anchor = warning(self.obs, m)
        frozen = (*self.obs, self.image, *self.edges, m, anchor)
        initial = [x.clone() for x in frozen]
        ids = np.array([2, 6])
        edited, direct = self.image.clone(), m.clone()
        for a, b in ((0, 1), (1, 0)):
            for tile in ids:
                edited[a, :, tile] = self.image[b, :, tile]
                direct[a, tile] = m[b, tile]
        with patch.object(self.net, 'encode', wraps=self.net.encode) as encode, \
                patch.object(swap, 'warning', wraps=warning) as score:
            logits = swap.exchange_pair(self.net, self.obs, self.image, self.edges, m, anchor, ids)
        encode.assert_called_once()
        self.assertTrue(torch.equal(encode.call_args.args[1], edited))
        self.assertIs(encode.call_args.args[2], self.edges)
        self.assertEqual(score.call_count, 2)
        self.assertTrue(torch.equal(score.call_args_list[1].args[1], direct))
        for call in score.call_args_list:
            self.assertIs(call.args[0], self.obs)
            self.assertIs(call.args[2], anchor)
        state, forecast = self.net.encode(self.obs, edited, self.edges)
        raw = self.net.knots(self.obs, state, forecast)
        for row, knots in zip(logits, (raw, direct), strict=True):
            self.assertTrue(torch.equal(row, warning(self.obs, knots)[0]))
        self.assertFalse(torch.equal(*logits))
        for old, new in zip(initial, frozen, strict=True):
            self.assertTrue(torch.equal(old, new))

    @torch.no_grad()
    def test_restore_uses_same_inputs_and_changes_incoming_content(self):
        m = swap.predict(self.net, self.obs, self.image, self.edges)
        with patch.object(self.net, 'encode', wraps=self.net.encode) as encode:
            reset = swap.predict(self.net, self.obs, self.image, self.edges, restore=True)
        encode.assert_called_once_with(self.obs, self.image, self.edges, restore=True)
        state, forecast = self.net.encode(self.obs, self.image, self.edges, restore=True)
        self.assertTrue(torch.equal(reset, self.net.knots(self.obs, state, forecast)))
        self.assertFalse(torch.equal(reset, m))

    @torch.no_grad()
    def test_pair_replay_fold_routing_and_missing_motion(self):
        m = swap.predict(self.net, self.obs, self.image, self.edges)
        p = warning(self.obs, m)[0].sigmoid()
        saved = dict(risk=p.numpy().copy(), motion=m.numpy().copy())
        x = np.ones(8)
        case = (0, 0, 1, 2, [3], dict(true=np.array([3]), shifted=np.array([5])), x, x, x)
        other = (1, 3, 4, *case[3:])
        args = (self.net, 'surface_6801', [case, other], 0, self.image, self.obs, self.edges)
        rows, error = swap.pair_rows(*args, saved)
        np.testing.assert_array_equal(error, np.zeros(2))
        self.assertEqual([(v['name'], v['stage']) for v in rows],
                         [(key, stage) for key in ('true', 'shifted') for stage in swap.STAGES])
        self.assertTrue(all(v['stable'] == 3 and v['fold'] == 0 for v in rows))
        for key, value in [('risk', .1), ('motion', .1), ('motion', np.nan)]:
            corrupt = saved[key].copy()
            corrupt.flat[-1] += value
            with self.assertRaisesRegex(ValueError, 'risk or motion replay'):
                swap.pair_rows(*args, {**saved, key: corrupt})

    def test_signed_risk_change_uses_same_stable_action(self):
        before = np.array([[3., 1., 5.], [1., 0., 2.]])
        after = np.array([[1., 1., 3.], [2., 0., 4.]])
        self.assertEqual(swap.effects(before, after, 0, 2),
                         dict(original=2., edited=-1., drop=2., rise=1., effect=3.,
                              stable_effect=4., selectivity=-1.))
        self.assertIsNone(swap.effects(before, after, 0, None)['selectivity'])
        self.assertEqual(swap.effects(before, after, 2, 0)['selectivity'], 1.)

    def test_exact_roster_and_paired_subtraction(self):
        action, y, _, cases = cohort()
        roster = swap.validate_cases(cases, y, action)
        rows = []
        for (h, k, d, name), stable in roster.items():
            value = dict(true=2., shifted=2., matched=3., clear=1.)[name]
            ctrl = None if stable is None else (4. if name == 'matched' else 1.)
            rows.append(dict(h=h, k=k, d=d, name=name, fold=h//3 % 4, parent=h//3+1, tiles=1,
                             stage='raw', model='surface_6801', original=0., stable=stable,
                             drop=value, rise=0., effect=value, stable_effect=ctrl,
                             selectivity=None if ctrl is None else value-ctrl))
        result = swap.contrast(rows[::-1], roster)
        self.assertEqual(result['true_vs_shifted']['effect']['tie'], 90)
        self.assertEqual(result['true_vs_shifted']['selectivity']['tie'], 62)
        paired = result['matched_vs_clear']
        self.assertEqual(paired['effect']['positive'], 89)
        self.assertEqual(paired['selectivity']['negative'], 61)
        self.assertEqual(paired['selectivity']['macro'], -1.)
        self.assertEqual(paired['selectivity']['mean'], -1.)
        json.dumps(result, allow_nan=False)
        for invalid in (rows[:-1], rows+[rows[0]], [dict(rows[0], stage='motion'), *rows[1:]],
                        [dict(rows[0], fold=3), *rows[1:]], [dict(rows[0], tiles=2), *rows[1:]]):
            with self.assertRaises(ValueError):
                swap.contrast(invalid, roster)

    def test_no_repeated_history_or_wrong_stable_or_wrong_addresses(self):
        action, y, _, cases = cohort()
        for invalid in (cases[:-1]+[cases[0]], cases[:-1]):
            with self.assertRaisesRegex(ValueError, 'flip roster'):
                swap.validate_cases(invalid, y, action)
        for i, value in ((4, [12]), (5, dict(cases[0][5], shifted=np.array([2]))),
                         (5, dict(cases[0][5], clear=np.array([1])))):
            row = list(cases[0])
            row[i] = value
            with self.assertRaises(ValueError):
                swap.validate_cases([row, *cases[1:]], y, action)

    def test_restoration_keeps_contacts_and_all_parent_denominators(self):
        action, y, contact, _ = cohort()
        base = np.where(y, .8, .2)
        changed = base.copy()
        changed[0, 0] = .4
        changed[8, 1] = .5
        changed[1, 1] = .6
        records = []
        result = swap.restoration('surface_6801', action, y, contact, base, changed, records)
        self.assertEqual(len(records), 1326)
        self.assertEqual(len(result['parents']), 13)
        self.assertEqual(result['original']['alt']['win'], 208)
        self.assertEqual(result['original']['swap']['win'], 90)
        self.assertEqual(result['original']['did_logit']['win'], 62)
        self.assertEqual(result['alerts']['block'], dict(n=345, added=0, removed=1))
        self.assertEqual(result['alerts']['free'], dict(n=977, added=1, removed=0))
        self.assertEqual(result['alerts']['contact'], dict(n=4, added=1, removed=0))
        self.assertAlmostEqual(result['brier_change'], (.32+.21+.32)/1326)
        json.dumps(result, allow_nan=False)
        changed[0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, 'invalid restoration'):
            swap.restoration('surface_6801', action, y, contact, base, changed, [])

    def test_prequery_manifest_and_no_changed_motion(self):
        files = {'prequery.json': 'hash', 'surface_6801.npz': 'hash'}
        for seed in swap.f.SEEDS:
            files[f'blind_surface_{seed}.npz'] = 'hash'
            files.update({f'surface_{seed}_{fold}.pt': 'hash' for fold in range(4)})
        meta = dict(target='t', public='p', mapper='m', files=files, seeds=swap.f.SEEDS)
        root = Path('synthetic')
        with patch.object(swap.f, 'sha', return_value='hash'), \
                patch.object(Path, 'read_bytes', return_value=json.dumps(meta).encode()):
            swap.prequery_seal(root, meta)
            files['surface_6803_3.pt'] = 'other'
            with self.assertRaisesRegex(ValueError, 'prequery digest'):
                swap.prequery_seal(root, meta)
            p = np.zeros(swap.SHAPE, np.float32)
            m = np.zeros((39, swap.f.N, 2, 3), np.float32)
            x = dict(risk=p, motion=m)
            with patch.object(np, 'load', side_effect=[nullcontext(x), nullcontext(x)]):
                saved = swap.predictions(root, meta, 'surface_6801')
                np.testing.assert_array_equal(saved['risk'], p)
            m_other = m.copy()
            m_other[-1, -1, -1, -1] = .001
            with patch.object(np, 'load', side_effect=[nullcontext(x),
                              nullcontext(dict(risk=p, motion=m_other))]):
                with self.assertRaisesRegex(ValueError, 'predictions changed'):
                    swap.predictions(root, meta, 'surface_6801')

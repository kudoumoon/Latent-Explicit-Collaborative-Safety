"""Synthetic-only checks of C15-D address targets and held-out diagnostics."""
import json
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from experiments.E4_67C15_sources import role as d
from experiments.E4_67C15_sources import role_score as score


class RoleReadout(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(1504)
        self.roles = np.array([[0, -1, 1, 0]])
        self.gap = np.array([[[-.003, -.001, .2, .3], [.1, -.002, .1, .1]]])
        self.proof = np.zeros((1, 4, 4), bool)
        self.proof[0, 0, 3] = True

    def test_events_differ_and_boundary_is_not_penetration(self):
        y = d.supervision(self.roles, self.gap, self.proof)
        np.testing.assert_array_equal(y[0, :, :, 0],
                                      [[1, 0, 0, 0], [0, 0, 0, 0], [0, 1, 0, 0], [1, 0, 0, 0]])
        np.testing.assert_array_equal(y[..., 1], self.proof.transpose(0, 2, 1))
        for j in (1, 2):
            invalid = self.proof.copy()
            invalid[0, 0, j] = True
            with self.assertRaisesRegex(ValueError, 'without its penetrating role'):
                d.supervision(self.roles, self.gap, invalid)

    def test_training_selects_only_train_and_replays_packbits(self):
        ids = self.rng.choice(18720, size=144, replace=False)[None]
        role = np.full((1, 18720), -1)
        role[0, ids[0, :4]] = self.roles
        proof = np.zeros((1, 34, 18720), bool)
        proof[0, :4][:, ids[0, :4]] = self.proof
        gap = np.zeros((1, 2, 34))
        gap[:, :, :4] = self.gap
        x = dict(proof=np.packbits(proof, axis=-1), gap=gap, role=role, valid=np.ones_like(role, bool))
        info = dict(train=dict(data='train'), prep=d.PINS['prep1'], archive=d.targets.G2)
        with patch.object(d, 'N', 1), patch.object(d, 'check', return_value=info), \
                patch.object(d, '_npz', return_value=x) as read:
            y, audit = d.training(d.Path('only'), ids)
            read.assert_called_once_with(d.Path('only/train.npz'), 'train', d.targets.FIELDS)
        self.assertEqual(audit['positives'], [3, 1])
        np.testing.assert_array_equal(y[..., 1], proof[:, :, ids[0]].transpose(0, 2, 1))

    def inputs(self, k, m):
        r = self.rng.normal
        return dict(xyz=r(size=(k, 3)), actions=r(size=(m, 3)), score=r(size=k), time=r(size=k),
                    cv=r(size=(k, 5, 2)), quad=r(size=(k, 5, 2)), support=np.ones((k, 10)))

    def test_unsupported_motion_and_candidate_reversal(self):
        x = self.inputs(7, 34)
        x['support'][:3, :2] = 0
        z = self.rng.normal(size=(7, 11))
        f, b = d.design(x, z)
        x['actions'] = x['actions'][::-1]
        x['cv'][:3] += 20.
        x['quad'][:3] -= 20.
        fp, bp = d.design(x, z)
        np.testing.assert_array_equal(fp[:, ::-1], f)
        np.testing.assert_array_equal(bp[:, ::-1], b)

    def test_train_only_scaling_independent_outputs_and_dev_histories(self):
        k, m = 5, 34
        bank = [self.inputs(k, m) for _ in range(5)]
        x = {key: np.stack([row[key] for row in bank]) for key in bank[0]}
        z = self.rng.normal(size=(5, k, 11))
        y = self.rng.random((3, k, m, 2)) > .75
        base, b, target, params = d.baseline(x, z, y)
        source = self.rng.normal(size=(5, k, 17))
        value, weights = d.readout([z], source, target, b)
        y[..., 1] = ~y[..., 1]
        z[4] += 12.
        source[4] *= 10.
        after, b2, second, params2 = d.baseline(x, z, y)
        value2, weights2 = d.readout([z], source, second, b2)
        np.testing.assert_array_equal(params['scale'], params2['scale'])
        np.testing.assert_array_equal(weights['scale_1'], weights2['scale_1'])
        np.testing.assert_allclose(value2[0, ..., 0], value[0, ..., 0], atol=1.e-13)
        np.testing.assert_allclose(base[0, ..., 0], after[0, ..., 0], atol=1.e-13)
        self.assertFalse(np.array_equal(value[0, ..., 1], value2[0, ..., 1]))

    def test_moment_normal_equations_and_permutation(self):
        b = self.rng.normal(size=(4, 2, 34, 10))
        y = self.rng.normal(size=(4, 2, 34, 2))
        c = d.moments(b, y)
        np.testing.assert_allclose(c, d.moments(b[:, :, ::-1], y[:, :, ::-1]), atol=1.e-13)
        np.testing.assert_allclose(b.swapaxes(-1, -2) @ (b @ c-y)/34, -d.RIDGE*c, atol=1.e-13)

    def test_same_role_pair_partition(self):
        lengths = np.array([[1, 1, 1, 0]])
        eligible = np.ones_like(lengths, bool)
        rows, masks = score.pairs(self.gap, self.roles, self.proof, lengths, eligible)
        np.testing.assert_array_equal(rows[masks['partial']], [[0, 1, 1, 0], [0, 1, 1, 2]])
        np.testing.assert_array_equal(rows[masks['direct']], [[0, 0, 0, 1], [0, 0, 0, 2]])
        eligible[0, 2] = False
        _, missing = score.pairs(self.gap, np.where(self.roles == 1, -1, self.roles),
                                 self.proof, lengths, eligible)
        self.assertEqual(missing['no_proxy'].sum(), 1)
        rows, _ = score.pairs(self.gap, self.roles, self.proof, np.arange(4)[None], eligible)
        self.assertEqual(rows.shape, (0, 4))

    def test_oracle_and_blind_orders_can_disagree(self):
        rows = np.array([[0, 0, 0, 1]])
        scores = dict(test=np.array([[[8., 1., 0., 7.], [2., 10., 1., 3.]]]))
        self.assertEqual(score.margins(rows, self.roles, scores, False)['test'][0], -2.)
        self.assertEqual(score.margins(rows, self.roles, scores, True)['test'][0], 5.)
        with self.assertRaisesRegex(ValueError, 'empty oracle'):
            score.margins(rows, self.roles-3, scores, True)

    def test_negative_actor_and_grid_only_are_separate(self):
        h = np.array([[0, 1, 1, 0], [0, 1, 1, 2]])
        x = dict(kinds=np.array([[1, 1]]), gap=self.gap)
        label = np.array([['BLOCK', 'BLOCK', 'FREE', 'STOP']])
        grid = np.zeros((2, 1, 4), bool)
        grid[0, 0, 0] = True
        p = np.ones(2, bool)
        m = score.split_partial(h, p, x, grid, self.proof, label)
        np.testing.assert_array_equal(m['negative_other_rigid'], [1, 0])
        np.testing.assert_array_equal(m['isolated'], [0, 1])
        np.testing.assert_array_equal(m['full_grid_missing'], [1, 1])
        np.testing.assert_array_equal(m['full_grid_neither_proved'], [0, 1])
        grid[1, 0, 1] = True
        x['kinds'][0, 0] = 2
        second = score.split_partial(h, p, x, grid, np.zeros_like(self.proof), label)
        np.testing.assert_array_equal(second['negative_other_disc'], [1, 0])
        np.testing.assert_array_equal(second['grid_only'], [1, 1])

    def test_sparse_and_nested_statistics(self):
        history = np.array([0, 0, 1, 3, 6, 6])
        unit = np.arange(9)
        scenes = np.array([0, 0, 1])
        v = np.array([1., 1., 0., 1., 0., 0.])
        full = score.hierarchy(v, history, unit, scenes)
        self.assertEqual(full['macro'], .375)
        self.assertEqual(full['leave'], [0., .75])
        self.assertIsNone(score.hierarchy(v[:4], history[:4], unit, scenes)['leave'])
        self.assertIsNone(score.hierarchy(v[:0], history[:0], unit, scenes)['macro'])

    def test_ties_unavailable_and_topk(self):
        scores = {head+'_'+mode: np.zeros((1, 4, 4)) for head in d.HEADS for mode in d.MODES}
        proxy = d.supervision(self.roles, self.gap, self.proof)[..., 0].transpose(0, 2, 1)
        block = np.array([[True, True, True, False]])
        unit, scene = np.array([0]), np.array([0])
        report, first, masks = score.location(scores, proxy, self.proof, block, unit, scene)
        self.assertEqual(report['source']['BLOCK']['1']['role_H']['hits'], 1)
        self.assertEqual(report['proof']['BLOCK']['1']['role_H']['hits'], 0)
        self.assertEqual(report['proof']['BLOCK']['4']['role_H']['hits'], 1)
        np.testing.assert_array_equal(first['proof__role_H'], [[4, 0, 0, 0]])
        self.assertEqual(masks['no_proxy'].sum(), 1)
        rows, strata = score.pairs(self.gap, self.roles, self.proof, np.ones_like(block), block)
        results, _ = score.contrasts(scores, rows, strata, self.roles, unit, scene)
        self.assertEqual(results['oracle_mean']['partial']['role_H']['ties'], 2)
        self.assertEqual(results['all_max']['no_proxy']['role_H']['n'], 0)
        self.assertEqual(results['all_max']['partial']['role_H']['top_a'], 0)
        self.assertEqual(results['all_max']['direct']['role_H']['top_a'], 2)

    def test_synthetic_score_archive_preserves_full_grid_and_slate(self):
        labels = np.full((90, 34), 'FREE', dtype='U10')
        labels[:, 1] = 'STOP'
        h, a = np.nonzero(labels != 'STOP')
        labels[h[:228], a[:228]] = 'BLOCK'
        group = np.arange(90)//3
        info = dict(label=labels, ix=np.arange(labels.size).reshape(30, 3, 34),
                    scene=group % 22, group=group)
        roster = dict(groups=np.arange(90).reshape(30, 3), scenes=info['scene'])
        ids = np.tile(np.arange(144), (90, 1))
        scores = {head+'_'+mode: np.zeros((90, 34, 144)) for head in d.HEADS for mode in d.MODES}
        role = np.full((90, 152), -1)
        role[:, [0, 144]] = 0
        proof = np.zeros((90, 34, 152), bool)
        proof[h[:91], a[:91], 0] = True
        proof[h[91:130], a[91:130], 144] = True
        gap = np.ones((90, 2, 34))
        gap[:, 0][labels == 'BLOCK'] = -.002
        truth = dict(proof=np.packbits(proof, axis=-1), gap=gap, valid=np.ones_like(role, bool),
                     role=role, kinds=np.ones((90, 2), int))
        with TemporaryDirectory() as directory, \
                patch.object(score, 'read', return_value=(ids, scores, roster)), \
                patch.object(score, 'check', return_value=dict(dev=dict(data='fake'))), \
                patch.object(score, '_npz', return_value=truth), \
                patch.object(score.surface_age, 'cohort', return_value=info):
            out = d.Path(directory)
            score.main(out, None, 'test', out, None, None, None, None)
            result = json.loads((out/'summary.json').read_bytes())
            self.assertEqual(result['coverage']['grid_partial']['n'], 98)
            self.assertEqual(result['coverage']['partial']['n'], 137)
            with np.load(out/'private.npz', allow_pickle=False) as f:
                self.assertEqual(f['scope__direct'].sum(), 91)
                self.assertEqual(f['rows'].shape, (result['pairs_total'], 4))


if __name__ == '__main__':
    unittest.main()

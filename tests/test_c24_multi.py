from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import torch

from experiments.E4_67C24_reader import multi as m


def inputs():
    a = np.linspace(-2., 2., 34)
    moves = np.stack([np.cos(a), np.sin(a)], axis=1)
    moves[1] = 0.
    moves[3] = .75*moves[12]
    mask = np.ones((2, 34, 3), bool)
    mask[:, 1] = False
    mask[:, 0, 2] = False
    ids = np.where(mask, np.arange(3), -1)
    index = np.where(mask, ids+np.array([1, 4])[:, None, None], 0)
    return dict(mask=mask, index=index, ids=ids, h=np.arange(7*2*4.).reshape(7, 2, 4),
                moves=np.stack([moves]*2), keys=np.array(['001', '002']), group=np.arange(2),
                slots=np.ones(2, int), width=mask.sum(2), legal=mask.copy(),
                geo=np.ones((*mask.shape, 16)), q=np.ones((*mask.shape, 80)),
                segment=np.zeros((*mask.shape, 4)))


class MultiExport(unittest.TestCase):
    def test_training_only_targets_and_exclusions(self):
        x = inputs()
        truth = dict(labels=np.full((2, 34), 'BLOCK'), proof=x['mask'].copy())
        with patch.object(m.native, 'load', return_value=x), \
                patch.object(m.native, 'targets', return_value=truth) as targets:
            dev = m.collect('.', 'dev')
            targets.assert_not_called()
            self.assertFalse({'labels', 'proof', 'y'} & dev.keys())
            result = m.collect('.', 'train')
            targets.assert_called_once_with('.', x, 'train')
        for name in ('mask', 'proof', 'index'):
            self.assertFalse(result[name][:, [0, 1, 3, 12]].any())
        self.assertTrue((result['y'][:, [0, 1, 3, 12]] == -1).all())
        self.assertTrue((result['y'][:, 2] == 1).all())
        self.assertEqual(result['geo'].shape, (2, 34, 3, 96))
        self.assertEqual(result['h'].dtype, np.float64)
        self.assertEqual(result['h'].shape, (2, 4, 2, 4))
        for i in range(2):
            valid = dev['mask'][i]
            gathered = dev['h'][i, dev['index'][i]]
            np.testing.assert_array_equal(gathered[valid], x['h'][x['index'][i][valid]])
            self.assertFalse(gathered[~valid].any())

    def test_no_dev_targets_before_seal(self):
        x = inputs()
        # Three distinct locations for the geometry-only control. Equal toy
        # features create an exact tie whose order can depend on GEMM roundoff.
        x['geo'][..., :3] = np.eye(3)
        data = m.compact(x, np.broadcast_to(m.native.USE, x['moves'].shape[:2]))
        tr = dict(data, y=np.zeros((2, 34)), proof=np.zeros_like(data['mask']))

        def fake_fit(path, d, y, proof, groups, mode, device, batch_groups):
            self.assertEqual(batch_groups, 4)
            np.testing.assert_array_equal(groups, [[0], [1]])
            return m.train.Reader(2, 4, 96, mode=mode).double().eval(), {}

        with patch.object(m.native, 'targets', side_effect=AssertionError('evaluation')), \
                patch.object(m.train, 'fit', side_effect=fake_fit):
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(m.train.SEED)
                pred, traces = m.predict(Path('.'), tr, data, 'cpu')
        self.assertEqual(set(traces), set(m.FITS))
        self.assertFalse({'proof', 'label', 'y'} & pred.keys())
        for name in m.MODES:
            idx = pred['idx__'+name]
            self.assertTrue((idx[:, 1] == -1).all())
            self.assertTrue((idx[:, 0, 2:] == -1).all())
        np.testing.assert_array_equal(pred['idx__H'][..., 0], pred['idx__static'][..., 0])

    def test_charge_only_until_hit_and_reject_duplicates(self):
        mask = np.array([[[True]*4, [False]*4, [True, True, False, False]]])
        order = np.array([[[2, 3, 1, 0], [-1]*4, [0, 1, -1, -1]]])
        hits = np.array([[[False, True, True, False], [False]*4, [False]*4]])
        m.check_order(order, mask)
        paid = m.paid_queries(order, hits)
        np.testing.assert_array_equal(paid.sum(2), [[2, 0, 2]])
        self.assertEqual((hits & paid).sum(), 1)
        hits[0, 2, 3] = True
        with self.assertRaisesRegex(ValueError, 'unsupported hit'):
            m.paid_queries(order, hits)
        order[0, 0, 3] = 2
        with self.assertRaisesRegex(ValueError, 'repeated query'):
            m.check_order(order, mask)

    def test_label_and_index_mapping(self):
        x = inputs()
        idx = np.broadcast_to([2, 0, 1, -1], (2, 34, 4)).copy()
        idx[:, 0] = [1, 0, -1, -1]
        idx[:, 1] = -1
        for name in m.MODES:
            x['idx__'+name] = idx
            x['logit__'+name] = np.zeros((2, 34))
        proof = np.zeros_like(x['mask'])
        proof[:, 2, 1] = True
        obs = dict(proof=proof, c4_risk=np.zeros((2, 34)))
        with patch.object(m.native, 'targets', return_value=obs), \
                patch.object(m, 'c4_order', return_value=(idx, idx == 1)):
            y = m.outcomes(Path('.'), x)
        self.assertTrue(np.isnan(y['risk__H'][:, 1]).all())
        self.assertFalse(y['hit__H'][:, :2].any())
        np.testing.assert_array_equal(y['hit__H'][0, 2], [False, False, True, False])
        np.testing.assert_array_equal(y['order__H'], idx)

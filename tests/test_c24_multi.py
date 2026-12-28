import unittest
from unittest.mock import patch

import numpy as np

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

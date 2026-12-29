from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from experiments.E4_68C_future import transfer as t


class OldSlots(unittest.TestCase):
    def test_compact_swaps_match_addresses_and_fix_other_axis(self):
        size = t.native.TILES
        # The last two dangling edges disappear over successive pruning rounds.
        ids = np.array([0, 1, size, size+1, size+2, 2*size+2])
        donor = t.permutations(ids)
        for name, fixed in [('time', ids % size), ('space', ids//size)]:
            self.assertEqual(donor[name][0], 0)
            ix = donor[name][1:]-1
            np.testing.assert_array_equal(fixed, fixed[ix])
            np.testing.assert_array_equal(np.sort(ix), np.arange(len(ids)))
            np.testing.assert_array_equal(ix != np.arange(len(ids)), [1, 1, 1, 1, 0, 0])
        for idx in t.permutations(np.array([0, size+1])).values():
            np.testing.assert_array_equal(idx, [0, 1, 2])
        with self.assertRaises(ValueError):
            t.permutations(np.array([0, 0]))

    def test_next_slot_excludes_missing_prefix_padding_and_excluded_movement(self):
        ids = np.array([[[0, 1], [390, -1], [780, -1], [-1, -1]]])
        x = dict(mask=ids >= 0, ids=ids, slots=np.array([3]))
        valid = t.eligibility(x)
        np.testing.assert_array_equal(valid[0, :, :2], [[1, 1], [0, 1], [0, 0], [0, 0]])
        self.assertFalse(valid[..., 2:].any())
        table = np.zeros((1, 4, 7), bool)
        table[0, 0, 2] = True
        table[0, 3] = True
        target, shuffled = t.auxiliary_labels(table, valid)
        np.testing.assert_array_equal(target[0, :, 1], [1, 0, -1, -1])
        np.testing.assert_array_equal(shuffled[0, :, 1], [0, 1, -1, -1])
        np.testing.assert_array_equal(target[~valid], -1)
        self.assertFalse(table[0, 1].any())

    def test_same_source_compacted_once_and_observation_fields_only(self):
        ids = np.array([[[1, 0, 390], [390, 391, -1]]])
        mask = ids >= 0
        moves = np.ones((1, 2, 2))
        geo = np.zeros((*ids.shape, 96))
        geo[..., 15] = (1+ids//390)/11
        x = dict(keys=['005'], ids=ids, slots=np.array([3]), mask=mask,
                 index=np.array([[[2, 1, 3], [3, 4, 0]]]), moves=moves, geo=geo,
                 h=np.arange(20.).reshape(1, 5, 2, 2))
        panel = ({'005': {'slots': 3}}, {'005': {'sha': 'pin'}}, ['005'])
        rgb = np.zeros((3*390, 3))
        rgb[390] = 255
        with patch.object(t.native, '_panel', return_value=panel), \
                patch.object(t.native, '_fields', return_value=(rgb, moves[0])) as read:
            views, changed = t.views(Path('/project'), x, 'dev')
            read.assert_called_once_with(Path('/project/outputs')/t.native.GEOMETRY/'005.npz',
                                         'pin', ('R', 'moves'))
        np.testing.assert_array_equal(views['RGB']['h'][0, 3], 1.)
        np.testing.assert_array_equal(views['scene']['h'][0, 1], x['h'][0, 1:].mean(0))
        for name in t.SWAPS:
            np.testing.assert_array_equal(changed[name], mask)
            self.assertEqual(views[name]['index'][0, 0, 2], views[name]['index'][0, 1, 0])
            self.assertIs(views[name]['geo'], x['geo'])
        x['index'][0, 1, 0] = 2
        with self.assertRaisesRegex(ValueError, 'mapping'):
            t.compact_ids(x, 0)

    def test_group_weights_and_leave_one(self):
        masks = np.ones((3, 2), bool)
        new = np.array([[1, 1], [1, 1], [0, 0]], bool)
        old = ~new
        paired = t.grouped_delta(new, old, masks, np.array([105, 105, 1]))
        self.assertEqual(paired['macro_delta'], 0.)
        self.assertEqual(paired['leave_one_macro']['105'], -1.)
        self.assertEqual(paired['group_n_gain_loss']['1'], [2, 0, 2])
        self.assertEqual((paired['gain'], paired['loss']), (4, 2))


class MaskedReader(unittest.TestCase):
    def setUp(self):
        state = torch.random.get_rng_state()
        self.addCleanup(torch.random.set_rng_state, state)
        torch.manual_seed(6)
        self.model = t.TemporalReader(3, 96).double()
        ids = torch.tensor([[[1, 2, 3, 0], [4, 3, 0, 0], [0, 0, 0, 0]]])
        self.args = dict(h=torch.randn(1, 5, 2, 3, dtype=torch.double),
                         index=ids, mask=ids > 0, geo=torch.randn(1, 3, 4, 96, dtype=torch.double),
                         segment=torch.rand(1, 3, 4, 4, dtype=torch.double).softmax(-1),
                         moves=torch.tensor([[[.5, 0.], [0., .5], [0., 0.]]], dtype=torch.double),
                         slot=torch.tensor([[[0, 1, 2, -1], [1, 2, -1, -1], [-1, -1, -1, -1]]]))

    def test_no_readout_path_from_future_positions_or_padding(self):
        original = self.model(**self.args)
        self.args['h'][:, 0] += 100.
        self.args['h'][:, 3] -= 100.
        self.args['geo'][:, 0, 2] *= 100.
        after = self.model(**self.args)
        torch.testing.assert_close(original[2][..., :2], after[2][..., :2], rtol=0, atol=0)
        self.assertFalse(torch.equal(original[0], after[0]))
        for v in after:
            self.assertTrue(torch.isfinite(v).all())
        single = {k: a if k == 'h' else a[:, :1] for k, a in self.args.items()}
        for v, w in zip(after, self.model(**single), strict=True):
            torch.testing.assert_close(v[:, :1], w)

    def test_movement_invariance_auxiliary_gradient_and_checkpoint(self):
        outputs = self.model(**self.args)
        rev = {k: a if k == 'h' else a.flip(1) for k, a in self.args.items()}
        for v, w in zip(outputs, self.model(**rev), strict=True):
            torch.testing.assert_close(v, w.flip(1))
        label = torch.tensor([[1., 0., -1.]], dtype=torch.double)
        proof = torch.zeros_like(self.args['mask'])
        proof[0, 0, 0] = True
        target = torch.full_like(outputs[2], -1)
        target[0, 0, :2] = torch.tensor([1., 0.])
        loss, columns = t.objective(outputs, self.args, label, proof, target, True)
        plain, _ = t.objective(outputs, self.args, label, proof, target, False)
        torch.testing.assert_close(loss-plain, t.AUX*columns[-1])
        loss.backward()
        self.assertGreater(self.model.later[0].weight.grad.abs().sum().item(), 0)
        self.assertGreater(self.model.layers[0].weight.grad.abs().sum().item(), 0)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'model.pt'
            torch.save(dict(config=dict(channels=3, geometry=96), model=self.model.state_dict()), path)
            model = t.load(path, t.digest(path), 'cpu')
            for a, b in zip(outputs, model(**self.args), strict=True):
                torch.testing.assert_close(a, b)
            with self.assertRaisesRegex(ValueError, 'checkpoint'):
                t.load(path, 'wrong', 'cpu')


if __name__ == '__main__':
    unittest.main()

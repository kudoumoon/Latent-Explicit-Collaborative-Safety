import io
from types import SimpleNamespace
import unittest

import numpy as np

from experiments.E4_67C23_relation import dispatch as g


class Dispatch(unittest.TestCase):
    def test_bitmap_including_empty_masks(self):
        x = np.arange(47)
        for mask in (x < 0, x > 0, x % 3 == 0):
            raw, size = g.bitmap(x % 2 == 0, mask)
            self.assertEqual(raw, (mask.sum()+7)//8)
            self.assertGreater(size, 0)

    def test_nearest_removes_impossible_and_orders_ties(self):
        grid = np.array([[-1., 0.], [0., 0.], [1., 0.]])
        cells = np.arange(3)
        left = cells != 1
        q = cells == 1
        np.testing.assert_equal(g.nearest(grid, cells, left, q, 1.), [0])
        np.testing.assert_equal(g.nearest(grid, cells, cells == 2, q, 1.), [2])
        self.assertEqual(len(g.nearest(grid, cells, ~left, cells < 0, 1.)), 0)
        with self.assertRaises(ValueError):
            g.nearest(grid, cells, left, q, .9)

    def test_rank_weights_and_empty_or_overlapping_sets(self):
        cols = np.arange(0, 832, 13)
        bits = np.zeros((64, 2), bool)
        bits[[0, 2], 0] = bits[1, 1] = True
        p = {tag: np.array([0., 1.]) for tag in g.PREDICTORS}
        ranks = g.ranking(cols, bits, p)
        self.assertEqual(set(ranks), set(g.ARMS))
        for order in ranks.values():
            np.testing.assert_equal(np.sort(order), np.arange(64))
        np.testing.assert_equal(ranks['equal'][:3], [0, 1, 2])
        np.testing.assert_equal(ranks['H_hard'][:3], [1, 0, 2])
        np.testing.assert_equal(ranks['H_easy'][:3], [0, 1, 2])
        np.testing.assert_equal(g.greedy(bits[:, :0], np.empty(0)), np.arange(64))

    def test_selected_depth_only_and_layout(self):
        class Recorder(io.BytesIO):
            def read(self, n=-1):
                if self.tell() >= offset:
                    seen.append((self.tell()-offset, n))
                return super().read(n)

        sample = np.arange(2*64*3, dtype='<f8').reshape(2, 64, 3)
        storage = io.BytesIO()
        np.save(storage, sample)
        raw = storage.getvalue()
        offset, seen = len(raw)-sample.nbytes, []
        slots = np.stack((np.arange(0, 64, 2)[::-1], np.arange(1, 64, 2))).astype('u1')
        actual = list(g.selected_rows(Recorder(raw), slots))
        np.testing.assert_equal(actual, sample[np.arange(2)[:, None], slots])
        self.assertEqual(seen, [(24*(64*r+k), 24) for r in range(2) for k in sorted(slots[r])])
        for bad in (slots[:, :-1], slots+64, np.zeros_like(slots)):
            with self.assertRaises(ValueError):
                list(g.selected_rows(io.BytesIO(raw), bad))

    def test_reject_fold_overlap_and_wrong_predictions(self):
        cases = [SimpleNamespace(n=i+2, family=i, cells=np.array([13]), visible=[True],
                                 x={tag: np.ones((1, 2)) for tag in g.retain.LEARN})
                 for i in range(3)]
        data = dict(index=np.arange(2, 5), family=np.arange(3), cells=np.full(3, 13),
                    offsets=np.arange(4), visible=np.ones(3))
        for held in range(3):
            data[f'train_{held}'] = data['index'][data['family'] != held]
            for tag in g.retain.LEARN:
                data[f'{tag}_{held}'] = np.zeros(3)
                data[tag] = np.full(3, .5)
        g.validate_predictions(cases, data)
        data['H'][1] = .4
        with self.assertRaisesRegex(ValueError, 'fold predictions'):
            g.validate_predictions(cases, data)
        data['train_2'][0] = 4
        with self.assertRaisesRegex(ValueError, 'training fold'):
            g.validate_predictions(cases, data)

    def test_full_subset_can_lose_either_positive_or_negative_proof(self):
        full = np.array(['PASS', 'REJECT', 'UNKNOWN'])
        g.subset(full, full)
        g.subset(np.full(3, 'UNKNOWN'), full)
        for x in ('PASS', 'REJECT'):
            with self.assertRaises(ValueError):
                g.subset(np.full(3, x), full)

    def test_synthetic_prefix_and_active_cells(self):
        axis = (0., 1.)
        columns = np.arange(0, 832, 13)
        theta = g.seg.b.THETA[columns]
        xy = g.seg.expiry.CAMERA+1.3*np.column_stack((np.sin(theta), np.cos(theta)))
        xyz = np.column_stack((xy, np.ones(64)))
        path = g.seg.necessary(2, .5, .375)
        left = g.seg.possible(axis, columns, xyz)
        active = g.renew.carry(2, .75, .625, path & left, .375)
        bits = g.incidence(axis, columns, active)
        self.assertTrue(np.all(bits.any(0)[~left[active]]))
        start = dict(axes=np.array([[axis]]))
        plan = dict(rows=np.array([[0, 0, 2]]), columns=columns[None], t=np.array([.375]),
                    q=np.array([.5]), old=np.array([False]), path=np.packbits(path)[None],
                    halt=np.packbits(left)[None])
        old = dict(index=np.array([[0, 0]]), first=np.array([['UNKNOWN']]))
        replies = {g.retain.SCENES[0]+'_near_two__xyz': xyz[None]}
        data = g.write(start, plan, replies, old)
        self.assertEqual(data['ordinal'].nbytes, 128)
        self.assertFalse(g.admit(start, plan, replies, old, data)['grant'].item())
        plan['old'][0] = True
        self.assertTrue(g.admit(start, plan, replies, old, data)['grant'].item())

    def test_paired_loss_and_per_candidate_charge(self):
        ix = (0, 1, 0, 1)
        plan = dict(rows=np.array([ix[1:], [2, 0, 0]]), old=np.array([False, False]))
        start = dict(initial=np.full(g.seg.SHAPE, 'UNKNOWN'))
        full = np.full(g.seg.RESULT, 'UNKNOWN')
        full[ix] = 'PASS'
        grant = np.zeros((3, 2), bool)
        grant[0, 0] = True
        first = np.full((3, 2), 'UNKNOWN')
        truth = dict(gap=np.ones(g.seg.RESULT), last=np.full(g.seg.RESULT, .75),
                     stopped=np.ones(g.seg.RESULT+(6,)))
        schedule = dict(rows=np.array([[0, 0, 0, 0]]), pattern=np.array(['a']))
        states = {}
        for tag in g.ARMS:
            states[tag] = full.copy()
            states[tag+'_proof'] = np.ones((1, 3))
            schedule[tag] = np.arange(64)[None]
        states['first'][ix] = 'UNKNOWN'
        schedule['first'] = schedule['first'][:, ::-1]
        _, paired = g.pairs(schedule, states, plan['rows'])
        self.assertEqual(paired['first']['equal']['loss'], 1)
        scores, policies = g.score(start, plan, first, grant, states, full, truth, schedule)
        row = policies['first'][g.retain.SCENES[0]]
        self.assertEqual(row['columns'], 648*416+2*64+32)
        self.assertEqual(row['lost_pass'], 1)
        self.assertEqual(row['payload'], 2*128)
        self.assertEqual(scores[g.retain.SCENES[0]+'_read'][ix[1:]], 512)

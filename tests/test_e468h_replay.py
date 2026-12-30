"""Implementation invariants on synthetic tickets. No physical scores reported."""
import unittest
from tempfile import TemporaryDirectory
from pathlib import Path

import numpy as np
import torch

from experiments.E4_68H_relations import replay as m
from experiments.E4_68H_relations import events
from experiments.E4_68H_relations.interval import measure
from experiments.E4_68H_relations.tiles import table


class Replay(unittest.TestCase):
    def setUp(self):
        self.shape = (39, 34, 4, 2)
        self.book = {k: np.zeros(self.shape, bool) for k in
                     (*m.FIELDS, 'now', 'center_flow')}
        for k in ('old', 'drop'):
            self.book[k] = np.zeros((*self.shape, 2), bool)
        self.book['old'][0, 0, 1, 0] = True
        self.book['drop'][0, 0, 1, 0, 0] = True
        self.book['refute'][0, 0, 1, 0] = True

    def test_masks(self):
        self.book['hit'][0, 1, 3, 0] = True
        checks = m.masks(self.book)
        logits = np.zeros((3, *self.shape, 6))
        logits[:, 0, 0, 1, 0, 1] = 2.
        logits[:, 0, 1, 3, 0, 4] = 3.
        pre = m.apply(logits, checks['before'])
        post = m.apply(logits, checks['local'])
        self.assertTrue((pre[:, 0, 0] > post[:, 0, 0]).all())
        self.assertTrue((pre[:, 0, 1] < post[:, 0, 1]).all())
        self.assertEqual(np.count_nonzero(pre != post), 6)
        self.assertTrue(np.array_equal(m.apply(logits, checks['first']), pre))

    def test_overlap(self):
        self.book['hit'][0, 0, 1, 0] = True
        center = np.zeros((39, 34, 2), bool)
        held = {k: np.zeros((39, 34), bool) for k in
                ('center', 'y', 'contact', 'refute', 'gap', 'missing', 'border', 'hit')}
        for k in ('y', 'refute', 'hit'):
            held[k][0, 0] = True
        a = m.physical(self.book, center, np.zeros((39, 34)), held)
        self.assertEqual(a['events']['same_slot_new']['danger'], 1)
        self.assertEqual(a['events']['same_slot_held']['danger'], 1)
        self.assertEqual(a['alerts']['current']['missed'], 0)

    def test_table(self):
        tile = np.ones((3, 12, 12), float)
        tile[0, 6, 6] = .55
        direction = np.zeros((12, 12, 2))
        direction[..., 0] = 1.
        actions = np.zeros((34, 2))
        actions[1, 0] = 1.
        obs = table(measure(tile, direction, actions))
        self.assertTrue(obs['hit'][1, 1])
        self.assertTrue(obs['drop'][1, 1, 0])
        self.assertFalse(obs['drop'][1, 1, 1])

    def test_frozen_transfer(self):
        # A held row may be read without labels or purchased responses.
        with TemporaryDirectory() as tmp:
            saved = Path(tmp)
            seen = dict(scores=np.zeros((39, 34, 4, 2, 6)),
                        forecast=np.zeros((39, 34, 4, 2, 5)))
            for seed in m.f.SEEDS:
                np.savez(saved/f'relation_{seed}.npz', **seen)
            scores, forecast = m.read_out(saved, 'relation')
            self.assertEqual(scores.shape, (3, *self.shape, 6))
            rows = m.response_quality(forecast, forecast, np.zeros(self.shape[:-1], bool))
            self.assertIsNone(rows['sync_observed']['brier'])
            self.assertEqual(rows['sync']['n'], 39*34*4)

    def test_isolated_depth(self):
        a = torch.randn((4, 34, 4, 2, 14))
        g = torch.randn(4, 34)
        v, d = torch.randn(4, 4, 32), torch.rand(4, 34, 4, 2)
        read = events.represent
        self.assertTrue(torch.equal(read(a, g, v, d, 'simple'), read(a, g, -v, -d, 'simple')))
        self.assertFalse(torch.equal(read(a, g, v, d, 'depth'), read(a, g, v, -d, 'depth')))

"""Synthetic public rays and narrow HY channels. No training labels or files."""
import unittest

import numpy as np
import torch
from torch.nn import functional as F

from experiments.E4_68G_relations import align
from experiments.E4_68M_relations import material_edges as edges


def scene():
    rng = np.random.default_rng(11)
    z = rng.uniform(.15, 3., size=(1, 49, 30, 52)).astype(np.float32)
    z[0, 24, 0, 1] = 0.
    z[0, 36, 1, 0] = 0.
    z[0, 48, 0, 2] = 0.
    rgb = rng.integers(256, size=(*z.shape, 3), dtype=np.uint8)
    rgb[0, 48, 0, 0] = [255, 0, 64]
    rgb[0, 36, 0, 1] = [0, 255, 96]
    pose = np.tile(np.eye(4), (1, 49, 1, 1))
    k = np.array([[[120., 0., 6.], [0., 240., 6.], [0., 0., 1.]]])
    return dict(z=z, valid=z > 0., rgb=rgb, pose=pose, k=k)


class MaterialEdges(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.public = scene()
        cls.tokens = torch.randn(1, 5, 1560, 12, generator=torch.Generator().manual_seed(23),
                                 requires_grad=True)
        cls.bank = edges.build(cls.public, cls.tokens)

    def test_backward_queries_match_g4(self):
        addr, dx, dy = align.window('cpu')
        torch.testing.assert_close(self.bank.addr, addr)
        z = torch.from_numpy(self.public['z'][0, align.TAPS]).flatten(1)
        for t, frame in enumerate((24, 36)):
            # G4's last row queries 48 -> 36. Put the test frame in that slot.
            order = [0, 1, align.TAPS.index(frame), 3, 4]
            h, depth = self.tokens[0, order].detach(), z[order]
            features, valid = align.make_edges(h, depth, depth > 0., addr, dx, dy)
            torch.testing.assert_close(self.bank.valid[0, t], valid[4])
            torch.testing.assert_close(self.bank.geometry[0, t], features[4, ..., :8])
            torch.testing.assert_close(self.bank.hy[0, t], features[4, ..., 8:])

    def test_public_backprojection_and_colours(self):
        b = self.bank
        self.assertEqual(b.geometry.shape, (1, 2, 1560, 225, 8))
        self.assertEqual(b.xyz.shape, (1, 2, 1560, 3))
        self.assertEqual(b.xyzn.shape, (1, 1560, 3))
        self.assertEqual(b.valid.dtype, torch.bool)
        self.assertEqual(b.addr.dtype, torch.long)
        for field in (b.rgb, b.hy, b.shifted):
            self.assertEqual(field.shape, (1, 2, 1560, 225, 3))
            self.assertFalse(field.requires_grad)
            self.assertEqual(field.dtype, torch.float32)
        z = self.public['z'][0]
        for t, frame in enumerate((24, 36)):
            torch.testing.assert_close(b.xyz[0, t, 53], torch.tensor([.1, .05, 1.])*z[frame, 1, 1])
        torch.testing.assert_close(b.xyzn[0, 1], torch.tensor([.1, 0., 1.])*z[48, 0, 1])
        self.assertEqual(b.addr[0, 113].item(), 1)
        torch.testing.assert_close(b.rgb[0, 1, 0, 113], torch.tensor([1., 1., 32./255.]))

    def test_shift_only_past_hy(self):
        b = self.bank
        layers = self.tokens.detach()[0].view(5, 1560, 3, -1)
        values = F.normalize(layers-layers.mean(1, keepdim=True), dim=-1)
        for t, slot in enumerate((1, 2)):
            old = values[slot].view(30, 52, 3, -1).roll(15, 0).flatten(0, 1)
            ok = b.valid[0, t]
            rows = torch.tensor([0, 151, 806, 1559])
            src, rank = ok[rows].nonzero(as_tuple=True)
            src = rows[src]
            dst = b.addr[src, rank]
            expected = (values[4, src] * old[dst]).sum(-1)
            torch.testing.assert_close(b.shifted[0, t, src, rank], expected)
            self.assertFalse(torch.equal(b.hy[0, t, src, rank], expected))

    def test_unobserved_and_outside_edges_never_vote(self):
        b = self.bank
        self.assertFalse(b.valid[0, 0, 0, 113])
        self.assertTrue(b.valid[0, 1, 0, 113])
        self.assertFalse(b.valid[0, 1, 0, 127])
        self.assertFalse(b.valid[:, :, 2].any())
        self.assertEqual(b.addr[0, 111].item(), -1)
        self.assertFalse(b.valid[:, :, b.addr < 0].any())
        for field in (b.geometry, b.rgb, b.hy, b.shifted):
            self.assertFalse(field[~b.valid].any())
        self.assertFalse(b.xyz[0, 0, 1].any())
        self.assertFalse(b.xyzn[0, 2].any())

    def test_guard_wrong_depth_pose_or_cache(self):
        bad = scene()
        bad['valid'][0, 36, 1, 0] = True
        with self.assertRaisesRegex(ValueError, 'depth'):
            edges.build(bad, self.tokens)
        bad = scene()
        bad['pose'][0, 24, 1, 3] = .01
        with self.assertRaisesRegex(ValueError, 'stationary'):
            edges.build(bad, self.tokens)
        with self.assertRaisesRegex(ValueError, 'cache'):
            edges.build(self.public, self.tokens[:, :-1])

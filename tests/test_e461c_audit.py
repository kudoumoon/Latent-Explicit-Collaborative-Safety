import unittest
import numpy as np
from experiments.E4_61C_audit import environment as e


class Panel(unittest.TestCase):
    def test_factorial_labels(self):
        self.assertEqual(len(set(e.schedule())), 1764)
        for first in [(.32, 1.1), (.4, .8), (.6, .52)]:
            w = e.scene.make(first, (.008, .04), "occlusion", angle=26)
            expected = "FREE" if first[0] > .4 else "CONTACT" if first[0] == .4 else "PENETRATION"
            self.assertEqual(e.independent_truth(w, 0, .4, first), expected)

    def test_phase(self):
        a = np.zeros((12, 80, 4), dtype=[("point", "<f8", 3), ("row", "u1")])
        a["point"][..., 0] = np.arange(80)[None, :, None]
        p, ids = e.rotating(a)
        self.assertEqual(len(p), 240)
        self.assertEqual(len(set(p[:80, 0])), 80)
        self.assertTrue(np.all(ids//100 == np.arange(240)//80))


class Factor(unittest.TestCase):
    def test_affine_and_gradient(self):
        from experiments.E4_61C_audit import factor as f
        import torch
        with torch.random.fork_rng():
            torch.manual_seed(461)
            m = f.create("Separate", 8, 3)
            h = torch.randn(2, 3, 8, dtype=torch.double)
            x = torch.randn(2, 3, 6, 3, dtype=torch.double)
            z, _ = f.head(m, h, x, "Context")
            torch.testing.assert_close(z, f.fold_linear(m)(h).squeeze(-1))
            a, _ = f.head(m, h, x, "AV")
            for arm in ("Separate", "Stop"):
                b, _ = f.head(m, h, x, arm)
                torch.testing.assert_close(b, a)
                grad, = torch.autograd.grad(b.sum(), m.where.weight, allow_unused=True)
                self.assertEqual(grad is None, arm == "Stop")

    def test_prefix(self):
        import torch
        from experiments.E4_61C_audit import factor as f
        z = torch.tensor([[-2., .2, .4]], dtype=torch.double)
        y = torch.tensor([[0., 1., 0.]], dtype=torch.double)
        p = f.probability(z, "Prefix")
        torch.testing.assert_close(p, 1-(1-z.sigmoid()).cumprod(1))
        torch.testing.assert_close(f.loss(z, None, "Prefix", y, None, None, None),
                                   f.F.binary_cross_entropy(p, y.cumsum(1)))


class Replay(unittest.TestCase):
    def test_all_arms(self):
        import torch
        from experiments.E4_61C_audit import factor as f, replay
        with torch.random.fork_rng():
            torch.manual_seed(7)
            h = torch.randn(4, 3, 8, dtype=torch.double)
            x = torch.randn(4, 3, 6, 3, dtype=torch.double)
            for mode in f.MODES:
                m = f.create(mode, 8, 3)
                z, loc = f.head(m, h, x, mode)
                params = {k: v.numpy() for k, v in m.state_dict().items()}
                r, l = replay.forward(mode, params, h.numpy(), x.numpy())
                np.testing.assert_allclose(r, f.probability(z, mode).detach().numpy(), atol=1e-12)
                if mode in f.SHARED:
                    np.testing.assert_allclose(l, loc.detach().numpy(), atol=1e-12)
                else:
                    self.assertIsNone(l)


class Attrition(unittest.TestCase):
    def test_terminal_stage(self):
        from experiments.E4_61C_audit.trace import reason
        r = dict(raw=2, old=1, sensor=0, write=2, inside_loss=0, left=0, denied=1,
                 expired=0, joined=0, surface=0, retained=0)
        self.assertEqual(reason(r), "write+denied")
        r.update(write=1, joined=1)
        self.assertEqual(reason(r), "voxel")
        r.update(surface=1)
        self.assertEqual(reason(r), "capacity")


class UeAudit(unittest.TestCase):
    def test_ue_routes(self):
        from experiments.E4_61C_audit.audit import ue_actions
        for n in (1, 2):
            cmd = np.tile(np.eye(4), (n*2, 34, 5, 1, 1))
            cmd[:, :, -1, 0, 3] = np.tile([.46, .92], n)[:, None]
            axes = ue_actions({"commands": cmd, "pose": np.eye(4)[None]}, "ue")
            self.assertEqual(axes.shape, (n, 2, 4))

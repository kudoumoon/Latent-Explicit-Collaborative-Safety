import unittest

import numpy as np
import torch

from experiments.E4_61_exchange import implicit, memory, scene
from wms.spatial import Body, distances


class Implicit(unittest.TestCase):
    def test_signed_blocks(self):
        a = torch.tensor([[[.1, .3, .1, .1], [.2, .2, .2, .2]]], dtype=torch.double)
        p = torch.full((1, 4), .25, dtype=torch.double)
        v = torch.tensor([[[100.], [2.], [3.], [4.]]], dtype=torch.double)
        args = (torch.tensor([2, 0]), torch.tensor([0, 1, 1, 2]),
                torch.tensor([-1, 0, 0, 1]), 2)
        x = implicit.paired_blocks(a, p, v, *args)
        # Anchor and same-slot values are excluded after centering.
        torch.testing.assert_close(x[:, :, 0], a.new_tensor([[.15, 0.], [0., 0.]]))
        alt = implicit.paired_blocks(a, p, v[:, [0, 2, 1, 3]], *args)
        self.assertAlmostEqual(float(alt[0, 0, 0]), .35)
        with self.assertRaises(ValueError):
            implicit.paired_blocks(a, p * 2, v, *args)

    def test_grid(self):
        slot, idx = implicit.source_grid("cpu")
        self.assertEqual(len(idx), 6240)
        self.assertTrue(torch.all(idx[slot == 0] == -1))
        torch.testing.assert_close(idx[idx >= 0].unique(), torch.arange(300))
        self.assertTrue((idx[slot > 0] // 100 == slot[slot > 0] - 1).all())

    def test_prefix_and_availability(self):
        model = implicit.Reader(2, 4, 3).double()
        with torch.no_grad():
            model.risk.weight.zero_()
            model.risk.bias.fill_(-8.)
        x = torch.ones(1, 3, 2, dtype=torch.double)
        z = torch.ones(1, 3, 2, 4, dtype=torch.double)
        available = torch.tensor([[[False, True], [False, False], [True, False]]])
        risk, score, selected = model(x, z, available)
        self.assertEqual(selected.tolist(), [[1, -1, 0]])
        self.assertTrue((risk < .01).all() and (risk.diff() >= 0).all())
        torch.testing.assert_close(risk, model(x, z, ~available)[0])
        self.assertTrue(torch.isfinite(score).all())

    def test_shared_gradient_and_no_future_read(self):
        with torch.random.fork_rng():
            torch.manual_seed(461)
            model = implicit.Reader(2, 4, 3).double()
            x = torch.randn(1, 3, 2, dtype=torch.double)
            z = torch.randn(1, 3, 2, 4, dtype=torch.double)
            mask = torch.ones(1, 3, 2, dtype=torch.bool)
            risk, score, _ = model(x, z, mask)
            for output in (risk.sum(), score.sum()):
                g, = torch.autograd.grad(output, model.local.weight, retain_graph=True)
                self.assertGreater(g.abs().sum().item(), 0.)
            z[:, 2] *= -10.
            x[:, 2] *= 50.
            torch.testing.assert_close(risk[:, :2], model(x, z, mask)[0][:, :2])


class Explicit(unittest.TestCase):
    def setUp(self):
        self.empty = np.empty(0, memory.RECORD)
        self.path = np.array([[0., 0., 1.], [0., .4, 1.]])
        self.eye = self.path[0]

    def test_interval_contains_measured_min(self):
        rng = np.random.default_rng(461)
        for n in (1, 6, 48, 192):
            points = rng.uniform(-1., 1., (n, 3)) + self.eye
            rows = memory.write(self.empty, points, 1, 12, 40, self.eye)
            lo, hi = memory.bounds(rows, self.path)
            g = distances(points, self.path, Body.half).min() - Body.radius
            self.assertLessEqual(lo[0], g + 1e-12)
            self.assertLessEqual(g, hi[0] + 1e-12)

    def test_lost_edge_and_read_only(self):
        points = np.array([[0., y, 1.] for y in (.58, .61, .62)])
        rows = memory.write(self.empty, points, 1, 11, 40, self.eye)
        before = rows.tobytes()
        lo, hi = memory.bounds(rows, self.path)
        self.assertTrue(lo[0] < -.001 < hi[0])
        self.assertEqual(memory.request(rows, self.path, np.array([True])), 11)
        self.assertIsNone(memory.request(rows, self.path, np.array([False])))
        self.assertEqual(rows.tobytes(), before)

    def test_budget_and_score_limits(self):
        records = self.empty
        for i, y in enumerate((.45, .62, 1.3)):
            pts = np.array([[0., y, 1.]])
            records = memory.write(records, pts, i, i, 80, self.eye)
        self.assertEqual(records.nbytes, 80)
        self.assertEqual(memory.request(records, self.path, np.ones(2, bool),
                                        np.array([-100., 100.])), 0)
        self.assertIsNone(memory.request(records, self.path, np.array([False, True])))
        with self.assertRaises(ValueError):
            memory.write(records, pts, 0, 4, 80, self.eye)
        with self.assertRaises(ValueError):
            memory.bounds(records, self.path + [[0., 0., 0.], [0., 0., .1]])


class Environment(unittest.TestCase):
    def test_contact_and_history(self):
        for length in (.4, .6, .8):
            for offset, target in ((-.08, "PENETRATION"), (0., "CONTACT"), (.08, "FREE")):
                w = scene.make([length + offset, 1.1], (.008, .04), "occlusion")
                self.assertEqual(scene.truth(w, 0, length), target)
                self.assertEqual(scene.truth(w, 1, length), "FREE")
                for p, q in zip(w.poses[:-1], w.poses[1:], strict=True):
                    self.assertTrue((scene.gap(w, p[:2, 3], q[:2, 3]) > .001).all())

    def test_partial_occlusion_and_unseen(self):
        clear, partial, missing = [scene.make([.8, .4], view=v)
                                   for v in ("turn", "occlusion", "missing")]
        def support(w, i):
            return np.count_nonzero(scene._render(w, i, 80, 60)[2] == 0)
        self.assertTrue(0 < support(partial, 1) < support(clear, 1))
        self.assertFalse(any(support(missing, i) for i in range(13)))
        rgb, depth, pose = scene.observe(clear, 12)
        self.assertEqual(rgb.shape, (480, 832, 3))
        self.assertEqual(depth.shape, (60, 80))
        self.assertTrue(np.isfinite(depth).all() and depth.min() > 0.)
        np.testing.assert_allclose(pose[:3, 3], [0., 0., 1.])
        np.testing.assert_array_equal(rgb, scene.observe(missing, 12)[0])


class Exchange(unittest.TestCase):
    def test_missing_frame_is_not_negative_evidence(self):
        records = np.empty(0, memory.RECORD)
        path = np.array([[0., 0., 1.], [0., .4, 1.]])
        scores = np.zeros(300)
        scores[[7, 105]] = [10., 2.]
        available = np.ones(300, dtype=bool)
        for t in range(4):
            self.assertEqual(memory.select_tile(records, path, available, scores), 7)
            records = memory.write(records, np.array([[1., 1., 1.]]),
                                   t+1, 100*t+7, 160, path[0])
        self.assertEqual(memory.select_tile(records, path, available, scores), 105)
        available[:] = False
        self.assertIsNone(memory.select_tile(records, path, available, scores))

    def test_physical_witness_has_priority(self):
        path = np.array([[0., 0., 1.], [0., .4, 1.]])
        rows = memory.write(np.empty(0, memory.RECORD), np.array([[0., .45, 1.]]),
                            6, 500, 40, path[0])
        mask = np.ones(300, dtype=bool)
        scores = np.arange(300.)
        self.assertEqual(memory.select_tile(rows, path, mask, scores), 100)
        mask[100] = False
        self.assertEqual(memory.select_tile(rows, path, mask, scores), 299)

    def test_prefix_keeps_earlier_localization(self):
        model = implicit.Reader(1, 1, 1).double()
        with torch.no_grad():
            for layer in (model.local, model.where, model.context):
                layer.weight.fill_(1.)
                layer.bias.zero_()
        z = torch.tensor([[[[2.], [0.]], [[-1.], [.5]]]], dtype=torch.double)
        x = z.new_zeros(1, 2, 1)
        _, _, selected = model(x, z, torch.ones(1, 2, 2, dtype=torch.bool))
        self.assertEqual(selected.tolist(), [[0, 0]])

    def test_verifier_pose_and_line_of_sight(self):
        w = scene.make([1.1, 1.1])
        _, depth, pose = scene.observe(w, 0)
        np.testing.assert_allclose(-pose[:3, 2], [0., 1., 0.])
        # The upper centre near the eventual eye is within the depth frustum.
        local = (np.array([0., 0., 1.35]) - pose[:3, 3]) @ pose[:3, :3]
        u = round(39.5 + (640 * 480 / 720 / 10.4) * local[0] / -local[2])
        v = round(29.5 - (640 * 480 / 720 / 8.) * local[1] / -local[2])
        self.assertTrue(0 <= u < 80 and 0 <= v < 60)
        self.assertGreater(depth[v, u], -local[2])

    def test_independent_route_distances(self):
        pairs = scene.distance_pairs()
        self.assertEqual(len(set(pairs)), 49)
        levels = set(x for x, _ in pairs)
        for fixed in levels:
            self.assertEqual({x for x, y in pairs if y == fixed}, levels)
            self.assertEqual({y for x, y in pairs if x == fixed}, levels)


class Projection(unittest.TestCase):
    def test_padded_grid(self):
        from experiments.E4_61_exchange.extract import compact
        with torch.random.fork_rng():
            torch.manual_seed(461)
            slot, ids = implicit.source_grid("cpu")
            receiver = torch.arange(4)
            a = torch.randn(2, 4, 6240, dtype=torch.double)
            p = torch.randn(2, 6240, dtype=torch.double).softmax(-1)
            v = torch.randn(2, 6240, 6, dtype=torch.double)
            ref = implicit.paired_blocks(a, p, v, receiver, slot, ids, 300)
            z = compact(a, p, v, receiver, slot, ids, torch.bincount(ids[ids >= 0]))
            torch.testing.assert_close(ref, z, rtol=1e-11, atol=1e-11)


class Budget(unittest.TestCase):
    def test_streaming_and_batched_index_match(self):
        from experiments.E4_61_exchange import bench
        from experiments.E4_59_recheck.physical import RAYS
        d = np.random.default_rng(461).uniform(.5, 3., (13, 60, 80))
        poses = np.tile(np.eye(4), (13, 1, 1))
        poses[:, 1, 3] = np.linspace(-1., 0., 13)
        all_rows = bench.patches(d, poses)
        records = np.empty(0, memory.RECORD)
        for t in range(1, 13):
            eye = poses[t, :3, 3]
            for i in range(100):
                u, v = divmod(i, 10)
                k = np.s_[6*u:6*u+6, 8*v:8*v+8]
                p = (d[t][k][..., None] * RAYS[k]).reshape(-1, 3) + eye
                records = memory.write(records, p, t, (t-1)*100+i, 3000, eye)
        np.testing.assert_array_equal(records, bench.retain(all_rows, poses, 3000))
        full = bench.column_storage(d, poses)
        for b in bench.BUDGETS:
            points, ids = bench.subsample(full, b)
            self.assertTrue(len(points) <= b//25 and np.all((ids >= 0) & (ids < 300)))
        d[1, 1, 1] = np.nan
        with self.assertRaises(ValueError):
            bench.patches(d, poses)


class Training(unittest.TestCase):
    def test_paired_branch_and_counterfactual(self):
        from experiments.E4_61_exchange.train import predict, objective
        with torch.random.fork_rng():
            torch.manual_seed(461)
            head = implicit.Reader(2, 3, 4).double()
            h = torch.randn(4, 3, 2, dtype=torch.double)
            x = torch.randn(4, 3, 5, 3, dtype=torch.double)
            ref, loc, _ = head(h, x, torch.ones(4, 3, 5, dtype=torch.bool))
            z, peaks = predict(head, h, x, "AV")
            torch.testing.assert_close(1-(1-z.sigmoid()).cumprod(1), ref)
            torch.testing.assert_close(peaks, loc)
            sw, alt = predict(head, h, x, "SwapWeights")
            torch.testing.assert_close(alt, loc)
            ctx = head.context(h)
            latent = (head.local(x)+ctx.unsqueeze(2)).tanh()
            w = head.where(latent).softmax(2)
            other = w[[1, 0, 3, 2]]
            direct = head.risk(torch.cat((ctx, (other*latent).sum(2)), dim=2))
            torch.testing.assert_close(sw, direct[..., 0])
            self.assertGreater((sw-z).abs().max().item(), 0)
            y = torch.zeros_like(z)
            y[:, 1] = 1
            valid = 1-y.cumsum(1)+y
            target = (x[..., 0] > 0).double()
            loss = objective(z, peaks, "AV", y, valid, target, target.mean())
            loss.backward()
            self.assertTrue(all(torch.isfinite(p.grad).all() for p in head.parameters()))

    def test_cpu_replay_and_ranking(self):
        from experiments.E4_61_exchange.train import predict, ARMS, EXTRA
        from experiments.E4_61_exchange.verify import forward
        from experiments.E4_61_exchange.metrics import comparisons
        with torch.random.fork_rng():
            torch.manual_seed(461)
            model = implicit.Reader(2, 49, 4).double()
            h = torch.randn(4, 3, 2, dtype=torch.double)
            z = torch.randn(2, 4, 3, 300, 48, dtype=torch.double)
            w = torch.randn(4, 3, 300, 1, dtype=torch.double)
            state = dict(model=model.state_dict(), norm=[torch.zeros(2), torch.ones(()),
                                                       torch.zeros(49), torch.ones(49)])
            for key in ARMS+EXTRA:
                ctx = torch.zeros_like(h) if key == "Trajectory" else h
                v = z[int(key == "Shift")]
                if key == "Wrong":
                    v = v[[1, 0, 3, 2]]
                if key in ("Trajectory", "Context", "Window"):
                    v = torch.zeros_like(v)
                x = torch.cat((w, v), dim=3)
                logit, loc = predict(model, ctx, x if key != "Context" else x*0, key)
                p, a = forward(state, [t.numpy() for t in (h, w, z)], np.arange(4), key)
                np.testing.assert_allclose(p, 1-(1-logit.sigmoid()).cumprod(1).detach().numpy())
                np.testing.assert_allclose(a, loc.detach().numpy())
        from experiments.E4_58_reader.fit import design
        rows = design()
        block = np.array([bool(r["block"]) for r in rows])
        left, other = comparisons(rows, block)
        for a, b in (left, other):
            self.assertTrue(len(a) > 0 and block[a].all() and not block[b].any())
            self.assertTrue(all(rows[i]["end_m"] == rows[j]["end_m"] for i, j in zip(a, b)))

    def test_full_layout_fold_pairs(self):
        from experiments.E4_61_exchange.train import paired_routes
        folds = np.tile(np.repeat(np.arange(24) % 6, 18), 2)
        for f in range(6):
            ix = np.flatnonzero(folds == f)
            self.assertEqual(len(ix), 144)
            self.assertTrue(paired_routes(ix))
            self.assertTrue(paired_routes(np.flatnonzero(folds != f)))
            self.assertFalse(paired_routes(ix[:-1]))
            ix[[1, 3]] = ix[[3, 1]]
            self.assertFalse(paired_routes(ix))

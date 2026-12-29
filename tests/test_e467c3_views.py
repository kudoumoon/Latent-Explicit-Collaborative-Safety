import unittest

import numpy as np

from experiments.E4_67C3_views.pairs import pairs, slots


class ViewTest(unittest.TestCase):
    def test_correspondence(self):
        self.assertEqual(slots(3), [(0, 2), (2, 0)])
        x = dict(K_rgb=np.array([[430., 0, 415.5], [0, 430., 239.5], [0, 0, 1.]]),
                 camera_cv=np.tile(np.eye(4), (13, 1, 1)), depth_m=np.ones((13, 480, 832)))
        x['depth_m'][4, :32, :32] = 2
        x['depth_m'][12, -32:, -32:] = 0
        a = pairs(x, 3)
        self.assertTrue((a[:, [0, -1]] == -1).all())
        self.assertTrue((a[:, 1:-1] == np.arange(1, 389)).all())

    def test_conservation(self):
        from experiments.E4_67C3_views.model import adjust
        p = np.zeros((3, 82))
        p[:, [2, 7, 80, 81]] = [.2, .3, .3, .2]
        p[1] = 0
        p[1, 81] = 1
        u = np.zeros((3, 80))
        u[:2, 7] = 1
        q = adjust(p, u)
        self.assertTrue((q[:, 80:] == p[:, 80:]).all())
        self.assertTrue((q[p == 0] == 0).all())
        self.assertGreater(q[0, 7], .3)
        self.assertTrue((q[1:] == p[1:]).all())

    def test_multi(self):
        from experiments.E4_67C3_views.model import route, UV
        a = np.full((390, 80), -1, int)
        a[0, :4] = [2, 2, 3, 2]
        a[1, :4] = [4, 6, 6, 6]
        p = np.zeros((390, 82))
        p[0, :4] = [.1, .2, .6, .1]
        cand, size, ranks, _ = route(a, UV, np.ones(390, bool), p)
        self.assertEqual(size.tolist()[:3], [2, 2, 0])
        self.assertEqual(ranks['CG'].tolist()[:3], [3, -1, -1])
        self.assertEqual(ranks['uniform'].tolist()[:3], [2, 6, -1])

    def test_fixed_pose(self):
        from experiments.E4_67C3_views.model import METHODS, SIM, CHANNELS, project
        from experiments.E4_67C3_views.run import infer
        from experiments.E4_67C2_local.geometry import addresses
        from experiments.E4_67C2_local.run import query
        k = np.array([[430., 0, 415.5], [0, 430., 239.5], [0, 0, 1.]])
        cell, _, _ = project(k, np.eye(4))
        self.assertTrue((cell == np.arange(390)[:, None]).all())
        rng = np.random.default_rng(10)
        x = {m: rng.normal(size=(1170, 8)) for m in CHANNELS}
        model = {m: np.zeros(8) for m in CHANNELS}
        model.update(CH=np.eye(8), HH=np.eye(8), wrong=-np.eye(8))
        poses = np.tile(np.eye(4), (3, 1, 1))
        moves = np.zeros((34, 2))
        moves[:, 1] = 1
        moves[1] = 0
        moves[6:20, 0] = .2
        moves[20:, 0] = -.2
        obs = dict(K=k, poses=poses, moves=moves)
        w, _ = addresses(k, poses, moves)
        data = {}
        for key in ('CG', 'H'):
            data[key] = rng.dirichlet(np.ones(82), 1170)
            data[key+'_score'], data[key+'_loc'] = query(data[key], w)
        out, audit = infer(x, obs, data, model, np.tile(np.arange(390), (2, 1)))
        self.assertTrue((out['links'] == np.arange(390)).all())
        self.assertEqual(out['links'].shape, (2, len(METHODS), 390))
        self.assertTrue(audit[0]['covered'].all())
        for m in SIM:
            self.assertTrue((out[m+'_score'] == data['CG_score']).all())

    def test_grouping_and_rank(self):
        from experiments.E4_67C3_views.score import reduce_rows
        rows = [dict(group=g, n=n, value=dict(CH=y, CG=n)) for g, n, y in
                [(0, 1, 1), (0, 3, 0), (1, 1, 1), (2, 0, 0)]]
        a = reduce_rows(rows, True)
        b = reduce_rows(rows, False)
        self.assertEqual(a['methods']['CH']['macro'], .75)
        self.assertEqual(b['methods']['CH']['macro'], .625)
        self.assertEqual(a['methods']['CG']['leave'], [-.5, 0.])
        self.assertEqual(a['groups'], 2)

    def test_replay(self):
        from collections import Counter, defaultdict
        from tempfile import TemporaryDirectory
        from pathlib import Path
        from experiments.E4_67C3_views.model import SIM, CHANNELS, METHODS
        from experiments.E4_67C3_views.run import infer
        from experiments.E4_67C3_views.score import links_report
        from experiments.E4_67C2_local.geometry import addresses
        from experiments.E4_67C2_local.run import query
        rng = np.random.default_rng(312)
        k = np.array([[430., 0, 415.5], [0, 430., 239.5], [0, 0, 1.]])
        x = {m: rng.normal(size=(1170, 8)) for m in CHANNELS}
        model = {m: np.zeros(8) for m in CHANNELS}
        model.update(CH=np.eye(8), HH=np.eye(8), wrong=-np.eye(8))
        poses = np.tile(np.eye(4), (3, 1, 1))
        poses[2, 0, 3] = .18
        moves = np.zeros((34, 2))
        moves[:, 1] = 1
        moves[1] = 0
        moves[6:20, 0] = .2
        moves[20:, 0] = -.2
        obs = dict(K=k, poses=poses, moves=moves)
        w, _ = addresses(k, poses, moves)
        data = {}
        for key in ('CG', 'H'):
            data[key] = rng.dirichlet(np.ones(82), 1170)
            data[key+'_score'], data[key+'_loc'] = query(data[key], w)
        ref, _ = infer(x, obs, data, model)
        target = np.tile(np.arange(390), (2, 1))
        target[0, 10:] = -1
        out, audit = infer(x, obs, data, model, target)
        self.assertTrue(all(np.array_equal(out[k], ref[k]) for k in ref))
        counts = Counter()
        def save(key, mask, data):
            for v in data.values():
                self.assertTrue(np.isfinite(v[mask]).all())
        with TemporaryDirectory() as d:
            links_report(audit, out['links'], counts, defaultdict(Counter), save, Path(d), 'v')
        self.assertEqual(counts['all'], 400)
        self.assertGreater(counts['multi'], 0)

    def test_action_counts(self):
        from collections import Counter, defaultdict
        import io
        from experiments.E4_67C3_views.score import actions_report, ACTIONS
        labels = np.full(34, 'FREE', dtype='<U7')
        labels[6] = 'BLOCK'
        labels[0] = 'CONTACT'
        counts, unique = np.zeros((34, 3)), np.zeros((28, 3))
        counts[6, 1] = unique[0, 1] = 1
        data = dict(labels=labels, count=counts, unique=unique)
        pred = {}
        for m in ACTIONS:
            pred[m+'_score'] = np.zeros(34)
            pred[m+'_score'][6] = 1
            pred[m+'_loc'] = np.zeros(34, int)
            pred[m+'_loc'][6] = 1
            pred[m+'_loc'][1] = -1
        pred['CG_loc'][6] = 0
        pred['CG_score'][6] = 0
        found, swaps = {}, defaultdict(Counter)
        def save(key, mask, data):
            found[key] = {m: float(v[mask].sum()) for m, v in data.items()}
        actions_report(pred, data, Counter(), swaps, save, io.StringIO(), '0', 1)
        self.assertEqual(found['mirror_rank']['CG'], .5)
        self.assertEqual(found['mirror_strict']['CH'], 1)
        self.assertEqual(swaps['CH']['gain'], 1)

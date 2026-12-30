from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch
from torch.nn.functional import softplus

from experiments.E4_68G_relations.surface import View
from experiments.E4_68M_relations import probe_fit as p


def law():
    return dict(weight=torch.tensor([[2.], [.5]], dtype=torch.float64),
                bias=torch.tensor([-.7, .2], dtype=torch.float64))


def example():
    torch.manual_seed(11)
    b, t, n = 9, 5, 7
    ids = np.r_[0:3, 6:9]
    index = torch.arange(n)[None, None, :, None].expand(b, t, -1, 1)
    obs = torch.randn(b, t, n, 16)
    bank = torch.randn(b, t, n, 8)
    xyz = .2*torch.randn(b, t, n, 3)
    xyz[:, -1] = xyz[::3, -1].repeat_interleave(3, 0)
    valid = torch.ones((b, t, n), dtype=torch.bool)
    valid[:, :, -1] = False
    plane = torch.diag(torch.tensor([1., 1., 0.])).repeat(b, 1, 1)
    frame = View(xyz, valid, plane, plane.clone(), torch.zeros(b, 3))
    labels = torch.tensor([[2, 1, 0], [0, 1, 0], [0, 1, 0],
                           [2, 1, 0], [2, 3, 0], [0, 1, 0]])
    return (obs, index, torch.ones_like(index).float()), bank, frame, labels, ids


class ProbeFit(unittest.TestCase):
    def test_equal_events_oriented_pairs_and_repeated_endpoint_weights(self):
        *_, labels, _ = example()
        score = torch.arange(18).reshape(6, 3).float()/10.
        rank, n = p.paired_loss(score, labels, law(), False)
        endpoint, m = p.paired_loss(score, labels, law(), True)
        self.assertEqual((int(n), int(m)), (6, 6))
        # Event 0 has two copies of one positive. Event 1 includes a dual-source release.
        events = [[(0, 1, 0), (0, 2, 0)],
                  [(3, 5, 0), (4, 5, 0), (4, 3, 1), (4, 5, 1)]]
        r, e = 0., 0.
        for event in events:
            for i, j, a in event:
                w, b = ((2., -.7) if a == 0 else (.5, .2))
                r += softplus(score[j, a]-score[i, a])/(2*len(event))
                e += (softplus(-w*score[i, a]-b)+softplus(w*score[j, a]+b))/(4*len(event))
        torch.testing.assert_close(rank, r)
        torch.testing.assert_close(endpoint, e)
        stats = p.training_order(score[..., None], labels)
        self.assertEqual(stats['swap'], dict(n=4, wins=0, ties=0))
        self.assertEqual(stats['release'], dict(n=2, wins=1, ties=0))
        for order in ([2, 0, 1, 5, 3, 4], [3, 4, 5, 0, 1, 2]):
            for flag, ref in ((True, endpoint), (False, rank)):
                value, _ = p.paired_loss(score[order], labels[order], law(), flag)
                torch.testing.assert_close(value, ref)
        with self.assertRaisesRegex(ValueError, 'without activity'):
            p.flips(torch.zeros_like(labels))
        labels[0, 1] = 2
        with self.assertRaisesRegex(ValueError, 'source states'):
            p.flips(labels)

    def test_frozen_features_identity_and_training_isolation(self):
        x, bank, frame, labels, tr = example()
        test = np.arange(3, 6)
        x[0][test] = torch.nan
        bank[test] = torch.nan
        train_frame = frame.subset(tr)
        for arm in p.ARMS:
            base = 'material' if arm in ('rank', 'endpoint', 'teacher') else arm
            net = p.mm.Material(base, channels=8)
            fields = p.encode(net, x, bank, tr)
            self.assertTrue(all(not v.requires_grad for v in fields))
            self.assertFalse(net.field[-1]._forward_pre_hooks)
            zero = p.Probe()
            self.assertEqual(sum(a.numel() for a in zero.parameters()), 297)
            initial = p.predict(zero, fields, train_frame)
            original = p.mat.predict(net, x, bank, tr, frame)
            for key in initial:
                self.assertTrue(torch.equal(initial[key], original[key]), key)
            self.assertTrue((initial['moving'][..., -1] == -1.e4).all())
            teacher = torch.zeros_like(initial['moving']) if arm == 'teacher' else None
            head, trace = p.train(arm, fields, train_frame, tr, labels, law(), [(tr, None)], teacher)
            self.assertEqual(len(trace[0]), len(p.TRACE))
            self.assertEqual(trace[0][1], 0 if arm == 'teacher' else 6)
            self.assertEqual(trace[0][-1], 0.)
            self.assertGreater(trace[0][2], 0.)
            self.assertTrue(np.isfinite(trace).all())
            self.assertTrue(all(v.grad is None for v in net.parameters()))
            after = p.predict(head, fields, train_frame)
            self.assertTrue(torch.equal(initial['source'], after['source']))
            self.assertFalse(torch.equal(initial['motion'], after['motion']))
        for invalid in (test, np.array([0, 1, 6]), np.arange(9, 12), tr[::-1]):
            with self.assertRaisesRegex(ValueError, 'training triples'):
                p.local_rows(tr, invalid)

    def test_training_calibration_and_single_history_scoring(self):
        x, bank, frame, labels, tr = example()
        te = np.arange(3, 6)
        net = p.mm.Material('material', channels=8)
        fields, testing = (p.encode(net, x, bank, ids) for ids in (tr, te))
        head, trace = p.train('rank', fields, frame.subset(tr), tr, labels, law(),
                              [(tr, None)]*p.wide.STEPS)
        self.assertEqual(len(trace), 36)
        single = p.predict(head, testing.subset([1]), frame.subset(te[1:2]))
        fixed = torch.randn(3, 3)
        fitted, values, counts = p.evaluate(head, fields, testing, frame.subset(tr),
                                           frame.subset(te), labels.numpy(), fixed, law())
        torch.testing.assert_close(values['support'][1:2], single['moving'])
        self.assertEqual(counts['swap']['n'], 4)
        self.assertTrue(torch.equal(values['fixed'], fixed))
        for key in ('fixed_law_risk', 'static_risk', 'risk'):
            self.assertTrue((values[key]+1.e-6 >= fixed.sigmoid()).all())
        expected = p.readout(values['support'].amax(-1, keepdim=True), fixed, law())
        self.assertTrue(torch.equal(values['fixed_law_risk'], expected['risk']))
        static = p.support(frame.subset(te), testing.source, torch.zeros_like(testing.motion))
        expected = p.readout(static.amax(-1, keepdim=True), fixed, fitted)
        self.assertTrue(torch.equal(values['static_risk'], expected['risk']))

    def test_restore_rejects_wrong_fold_or_parent(self):
        tr, te = np.arange(3), np.arange(3, 6)
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp)
            model = p.mm.Material('material')
            files = {}
            p.fit.nested.save(out, 'effect_6801_0.pt', model, [0.]*36, tr, files, arm='effect',
                              seed=6801, fold=0, test=te.tolist(), net_arm='material',
                              readout={'effect': law()})
            meta = dict(files=files)
            net, original = p.restore(out, meta, 'effect', 6801, 0, tr, te, 'cpu')
            self.assertTrue(torch.equal(original['weight'], law()['weight']))
            self.assertFalse(net.training or any(v.requires_grad for v in net.parameters()))
            for rows, test in ((te, tr), (tr, np.arange(6, 9))):
                with self.assertRaisesRegex(ValueError, 'cross-fold'):
                    p.restore(out, meta, 'effect', 6801, 0, rows, test, 'cpu')
            files['effect_6801_0.pt'] = 'unverified'
            with self.assertRaisesRegex(ValueError, 'checkpoint'):
                p.restore(out, meta, 'effect', 6801, 0, tr, te, 'cpu')

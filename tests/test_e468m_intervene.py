import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from experiments.E4_68M_relations import intervene as m


class Intervene(unittest.TestCase):
    def test_independent_tap_48_transplants(self):
        src = torch.arange(2*5*7*3).reshape(2, 5, 7, 3)
        x = src.clone()
        a, b = np.array([0, 3]), np.array([1, 6])
        z = m.exchange(x, a, b).reshape(3, *x.shape)
        torch.testing.assert_close(src, x)
        torch.testing.assert_close(z[0], src)
        for j, mask in enumerate((a, b), 1):
            ref = src.clone()
            for i in mask:
                ref[:, -1, i] = src[:, -1, i].flip(0)
            torch.testing.assert_close(z[j], ref)
        for bad in [np.array([1, 1]), np.array([-1, 1]), np.array([7, 1]), a, b[:1]]:
            with self.assertRaises(ValueError):
                m.exchange(src, a, bad)

    def test_replay_one_pair(self):
        torch.manual_seed(11)
        b, t, n, a = 3, 5, 7, 2
        x = (torch.randn(b, t, n, 16), torch.randn(b, a, 4), torch.randn(b, a, t*n),
             torch.rand(b, a, t*n), torch.randn(b, a), torch.randn(b, a),
             torch.rand(b, a, 4, n), torch.zeros(b, t, n, 4, dtype=torch.int32),
             torch.rand(b, t, n, 4)/4)
        bank = torch.randn(b, t, n, 12)
        old = [v.clone() for v in (*x, bank)]
        masks = dict(matched=np.array([0, 3]), clear=np.array([1, 6]))
        for arm in m.METHODS:
            model = m.SourceRelation(arm, channels=12, width=8).eval()
            with torch.no_grad():
                z = m.swap_pair(model, bank, x, 2, 0, masks)
                base = model(bank[[2, 0]], tuple(v[[2, 0]] for v in x))
            self.assertEqual(z.shape, (3, 2, a, 7))
            np.testing.assert_allclose(z[0, ..., 0], base['risk'].sigmoid().numpy(), atol=1e-6)
            self.assertEqual(bool((z[..., 0] == z[:1, ..., 0]).all()), arm == 'geometry')
            self.assertTrue((z[..., 5] == z[:1, ..., 5]).all())
        for before, after in zip(old, (*x, bank)):
            torch.testing.assert_close(before, after)

    def test_ensemble_and_parent_units(self):
        score = np.array([.51, .51, .35], np.float32)
        self.assertLess(m.levels(score)[-1], .5)
        report = m.describe(np.array([[1.], [1.], [-1.]]), np.array([1, 1, 3]))
        self.assertEqual(report['positive'], [2])
        self.assertEqual(report['parents'], 2)
        self.assertEqual(report['macro'], [0.])
        self.assertEqual(report['parent_sign']['negative'], [1])
        self.assertNotIn('by_parent', report)

    def test_risk_and_alarm_direction(self):
        # Pair two has a stable union but a gain of active danger under fixed danger.
        code = np.array([[2, 0, 1], [0, 0, 3]])
        contact = np.array([[False, True, False], [True, False, False]])
        cases = [(0, 0, 1, 0, stable) for stable in ([1], [2], [])]
        data = np.zeros((3, 3, 3, 2, 3, 7), np.float32)
        data[:, :, 0, :, :, 0] = [[.75, .25, .75], [.25, .25, .75]]
        data[:, :, 1, :, :, 0] = [[.25, .5, .5], [.75, .25, .75]]
        data[:, :, 2, :, :, 0] = [[.5, .25, .75], [.25, .25, .75]]
        result = m.report(data, cases, code, contact, 'bound')
        json.dumps(result, allow_nan=False)
        diff = result['risk']['matched_vs_clear']
        self.assertEqual(diff['paired']['mean'], [.75]*4)
        self.assertEqual(diff['paired']['n'], 3)
        self.assertEqual(diff['all_stable']['selective']['n'], 2)
        self.assertEqual(diff['unchanged']['selective']['mean'], [1.]*4)
        self.assertEqual(diff['active_switch']['selective']['mean'], [.5]*4)
        counts = result['decisions']
        self.assertEqual(counts['flipped']['block']['matched']['removed'], [3]*4)
        self.assertEqual(counts['flipped']['block']['clear']['removed'], [0]*4)
        self.assertEqual(counts['flipped']['contact']['matched']['added'], [3]*4)
        self.assertEqual(counts['unchanged']['contact']['matched']['added'], [1]*4)
        self.assertNotIn('active', m.report(data, cases, code, contact, 'union'))
        result = m.report(data[:, :1], cases[:1], code, contact, 'geometry')
        self.assertEqual(result['risk']['clear']['active_switch']['stable']['n'], 0)
        code[1, 2] = 2
        with self.assertRaisesRegex(ValueError, 'source switch'):
            m.report(data, cases, code, contact, 'bound')

    def test_checkpoint_fold_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'bound_6801_0.pt'
            train, test = m.f.fold_ids(0)
            torch.save(dict(seed=6801, arm='bound', fold=0, train=test.tolist(),
                            test=train.tolist()), path)
            meta = dict(files={path.name: m.f.sha(path)})
            with self.assertRaisesRegex(ValueError, 'fold identity'):
                m.checkpoint(path.parent, meta, 'bound', 6801, 0, 'cpu')
            path.write_bytes(b'corrupt')
            with self.assertRaisesRegex(ValueError, 'hash'):
                m.checkpoint(path.parent, meta, 'bound', 6801, 0, 'cpu')


if __name__ == '__main__':
    unittest.main()

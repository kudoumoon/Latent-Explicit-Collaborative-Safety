"""C19-B synthetic checks. No benchmark or archived predictions."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from experiments.E4_67C19_validity import motion as m


def synthetic():
    # Each candidate moves right, picks point zero at .5 s. Only history zero is
    # verified there. In history one, the proxy enters the path at .75 s.
    n = 6
    xyz = np.tile([[.5, 0., 0.], [.9, 0., 0.]], (n, 1, 1))
    a = np.tile([[1., 0., 0.]], (n, 1, 1))
    support = np.ones((n, 2, 10))
    support[2, 0, 1] = 0.
    support[-1, :, 0] = 0.
    zero = np.zeros((n, 2, 5, 2))
    x = dict(xyz=xyz, actions=a, support=support, ids=np.tile([0, 1], (n, 1)),
             cv=zero, quad=zero.copy(), time=-np.ones((n, 2)))
    x['quad'][1, 0, 2, 0] = .25
    z = {'logit__'+k: np.zeros((n, 1)) for k in m.d.READS}
    z.update({'source__'+k: np.ones((n, 1, 2)) for k in ('H', 'geo')})
    m.forecast(x, z)
    role = np.full((n, 8), -1)
    role[:3, 0] = 1
    role[3, 1] = 1
    distance = np.full((n, 2, 8), np.inf)
    distance[:, 1][role == 1] = .01
    truth = np.full((n, 8, 5, 2), np.nan)
    truth[role == 1] = [.0, .6]
    truth[0, 0, 2] = [0., 0.]
    truth[1, 0, 3] = [.25, 0.]
    proof = np.packbits((role == 1)[:, None], axis=-1)
    target = dict(role=role, distance=distance, kinds=np.tile([2, 1], (n, 1)), targets=truth,
                  valid=np.ones_like(role, bool), proof=proof)
    labels = np.array(['BLOCK']*4+['CONTACT', 'FREE'])[:, None]
    return x, target, labels


class Motion(unittest.TestCase):
    def test_frame_height_and_unavailable(self):
        p = np.array([[.5, 0., 0.], [.5, .5, 0.]])
        a = np.array([[1., 0., 0.], [0., 0., 1.]])
        idx, node, margin = m.propose(p, np.zeros((2, 5, 2)), a, np.array([False, True]))
        np.testing.assert_array_equal(idx, [1, 1])
        np.testing.assert_array_equal(node, [2, 0])
        self.assertAlmostEqual(margin[0], -.001)
        self.assertLess(margin[1], margin[0])
        _, _, margin = m.propose(p, np.zeros((2, 5, 2)), a, np.zeros(2, bool))
        self.assertTrue(np.isneginf(margin).all())

    def test_proxy_node_grid_and_no_estimate(self):
        x, target, labels = synthetic()
        audit = m.validate(x, target, labels)
        for i, name in enumerate(('at', 'other_node', 'fine_only', 'elsewhere')):
            np.testing.assert_array_equal(np.flatnonzero(audit['cv_'+name]), [i])
        self.assertTrue(np.isnan(audit['cv_error'][3:]).all())
        self.assertTrue(np.isneginf(x['rank_discount'][2, 0]))
        self.assertAlmostEqual(x['rank_discount'][1, 0], m.R-.25)
        report = m.summarize(x, audit)
        self.assertEqual(report['forecasts']['cv']['BLOCK']['verified'], 1)
        self.assertEqual(report['forecasts']['cv']['FREE']['no_estimate'], 1)
        self.assertEqual(report['retention']['all']['n'], 5)
        self.assertEqual(report['retention']['dual']['n'], 4)
        self.assertAlmostEqual(report['retention']['all']['quarters']['2']['retained']
                               ['random']['verified'], .4)
        target['proof'][0] = 0
        with self.assertRaisesRegex(ValueError, '121-node'):
            m.validate(x, target, labels)

    def test_proxy_guard_and_ambiguity(self):
        x, target, labels = synthetic()
        target['targets'][0, 0, 2, 1] = m.R-.01-.5*m.oracle.TOL
        self.assertFalse(m.validate(x, target, labels)['cv_at'].any())
        target['distance'][0, 0, 0] = 0.
        with self.assertRaisesRegex(ValueError, 'unique rigid'):
            m.validate(x, target, labels)

    def test_uniform_boundary_and_empty(self):
        score = np.array([1., 2., 1., -np.inf, 5.])
        pool = np.array([True]*4+[False])
        np.testing.assert_allclose(m.quota(score, pool)[1], [.5, 1., .5, 0., 0.])
        np.testing.assert_array_equal(m.quota(score, ~np.ones_like(pool)), 0.)
        np.testing.assert_allclose(m.quota(np.full_like(score, -np.inf), pool)[1], .5*pool)

    def test_score_requires_genuine_blind_receipt_first(self):
        with TemporaryDirectory() as root, patch.object(m, 'check', return_value=dict(
                stage='blind', script='tampered')), patch.object(m, '_npz') as load:
            with self.assertRaisesRegex(ValueError, 'provenance'):
                m.score(None, Path(root), 'fake', None, None)
            load.assert_not_called()


if __name__ == '__main__':
    unittest.main()

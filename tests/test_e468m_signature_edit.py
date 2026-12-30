import unittest

import numpy as np

from experiments.E4_68M_relations import signature_edit as edit


class SignatureEdit(unittest.TestCase):
    def test_same_evidence_on_both_ends(self):
        pairs = dict(swap=np.array([[0, 0, 1, 0]]))
        panel = dict(local=np.array([[[1, 0, -1, -1]], [[0, 0, 0, -1]]]),
                     masks_active=np.array([[1, 1, 1, 0]]*2, bool), fold=np.zeros(2, int))
        g, pair = edit.make_groups(panel, pairs)
        np.testing.assert_array_equal(pair, [[[0, 1, 2, 3]]*2])
        np.testing.assert_array_equal(g[1, 0], [1, 1, 1, 3])

    def test_shared_endpoint_and_calibration(self):
        panel = dict(code=np.array([[2], [0], [0]]), contact=np.zeros((3, 1), bool),
                     component=np.zeros(3, int))
        pairs = dict(swap=np.array([[0, 0, 1, 0], [0, 0, 2, 0]]))
        p = np.zeros((2, 2, 16))
        p[:, 0, 1::2] = .7
        q = np.zeros((3, 1, 16))
        q[0, 0, 1::2] = .7
        row = dict(new_pair=p, base_pair=p.copy(), new=q, base=q.copy())
        a = edit.summarize(row, panel, pairs)['stable']
        self.assertEqual((a['gains'], a['both'], a['both_endpoints']), (2, 2, 1))
        row['base_pair'][0, 0, 14] = .6
        a = edit.summarize(row, panel, pairs)['stable']
        self.assertEqual((a['gains'], a['both'], a['necessary']), (2, 1, 1))

    def test_reject_identity_drift(self):
        left = dict(source=np.ones(2), fixed=np.zeros(2))
        with self.assertRaisesRegex(Exception, 'identity'):
            edit.intervention(left, dict(left, source=np.zeros(2)), None, None, None, None, None)

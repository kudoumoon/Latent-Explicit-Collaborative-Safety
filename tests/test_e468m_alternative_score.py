import unittest

import numpy as np

from experiments.E4_68M_relations import alternative_score as sc


def fixture():
    y = np.zeros((3, 3), bool)
    y[0, 0] = True
    contact = np.zeros_like(y)
    contact[2, 0] = True
    before = np.zeros_like(y, np.int8)
    before[:, 0] = 1
    ids = np.arange(3)
    g = np.zeros(3, int)
    panel = dict(y=y, contact=contact, eligible=np.ones(3, bool), linked=np.zeros(3, bool),
                 hy_pair=before, component=g, family=g+5, group=g, parent=g,
                 swap=np.array([[0, 0, 1, 0], [0, 0, 2, 0]]), alt=np.array([[0, 0, 0, 2]]))
    model = dict(ids=ids, **{k: y.copy() for k in sc.METHODS})
    model['unknown'][1, 0] = True
    model['positive'][2, 0] = True
    old = dict(ids=ids, hy_original=before, hy_joint=np.zeros_like(before))
    return panel, model, old


class Alternatives(unittest.TestCase):
    def test_known_repair_and_legal_costs(self):
        panel, z, old = fixture()
        methods = sc.align(panel, z, old)
        values = sc.ts.measurements(panel, methods)
        row = sc.summarize(values, list(methods), panel['eligible'])
        self.assertEqual(row['denominators']['false_free'], 7)
        self.assertEqual(row['denominators']['mixed_exact'], 1)
        joint = row['methods']['joint']
        self.assertEqual(joint['vs_m20']['original_miss'], [1, 0])
        self.assertEqual(joint['vs_m18']['swap_both'], [2, 0])
        self.assertEqual(joint['vs_m20']['alt_both'], [1, 0])
        self.assertEqual(joint['values']['group_exact'], 3)
        self.assertEqual(row['methods']['positive']['vs_m20']['false_contact'], [0, 1])
        self.assertEqual(sc.ledger(panel, methods)[1]['restored'], ['unknown'])

    def test_envelope_and_ids(self):
        panel, z, old = fixture()
        z['wrong'][0, 1] = True
        with self.assertRaisesRegex(ValueError, 'bounds'):
            sc.align(panel, z, old)
        z['wrong'][0, 1] = False
        old['hy_joint'][1, 0] = 1
        with self.assertRaisesRegex(ValueError, 'bounds'):
            sc.align(panel, z, old)
        z['ids'] = z['ids'][::-1]
        with self.assertRaisesRegex(ValueError, 'order'):
            sc.align(panel, z, old)

    def test_both_quotas_and_no_danger_loss(self):
        def check(all_gain, remote_gain, loss):
            rows = {k: dict(methods=dict(joint=dict(vs_m18=dict(miss=[0, loss],
                    false_free=[n, 0])))) for k, n in [('all', all_gain), ('remote', remote_gain)]}
            return sc.gate(rows, 'joint')['passes']
        self.assertTrue(check(20, 13, 0))
        self.assertFalse(check(19, 13, 0))
        self.assertFalse(check(20, 12, 0))
        self.assertFalse(check(40, 25, 1))

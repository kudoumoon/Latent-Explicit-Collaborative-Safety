import unittest
from experiments.E4_20_decision import audit


class TestDecision(unittest.TestCase):
    def test_contact_tie_and_unresolved(self):
        same = [['CONTACT', 'FREE'], ['FREE', 'CONTACT']]
        self.assertEqual(audit.common(same), dict(choices=[0, 1], preferred=[0], exact=True))
        self.assertEqual(audit.common([['UNKNOWN', 'PENETRATION']])['choices'], [])
        with self.assertRaises(ValueError):
            audit.common([])
        with self.assertRaises(ValueError):
            audit.common([['FREE', 'UNK']])

    def test_shared_action(self):
        group = [['FREE', 'CONTACT'], ['PENETRATION', 'FREE']]
        self.assertEqual(audit.common(group)['choices'], [1])
        self.assertEqual(audit.common(group), audit.common(group[::-1]))

    def test_identical_inputs(self):
        items = [dict(seed=1, side='left', requested='late', current='c', prefix='h',
                      v3=['PASS']*2, quadratic=['UNKNOWN']*2, world=str(i), truth=t)
                 for i, t in enumerate([['FREE', 'PENETRATION'], ['PENETRATION', 'FREE']])]
        for r in audit.attach(items):
            self.assertEqual(r['bounds']['prefix']['choices'], [])
            self.assertEqual(r['bounds']['current']['support'], 2)
            self.assertEqual(len(r['bounds']['future']['choices']), 1)

    def test_no_unearned_permission(self):
        self.assertIsNone(audit.choose(['PASS']*2, ['UNKNOWN']*2)['selected'])
        self.assertEqual(audit.choose(['REJECT', 'PASS'], ['FREE', 'CONTACT'])['selected'], 1)
        self.assertIsNone(audit.choose(['UNKNOWN']*2, ['FREE']*2)['selected'])
        self.assertEqual(audit.choose(['PASS']*2, ['FREE']*2)['selected'], 0)

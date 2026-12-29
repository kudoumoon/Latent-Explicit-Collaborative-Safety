import unittest

from experiments.E4_67C4_safety.decision import choose, evaluate


class Policy(unittest.TestCase):
    def test_budget_and_adjudication(self):
        x = dict(gap=-.01, decision='REJECT', sufficient=True, physical='PENETRATION')
        y = dict(gap=.02, decision='UNKNOWN')
        ob = dict(full=[[x]*3, [x]*3], recent=[[y]*3, [y]*3])
        p = choose(dict(joint=[1, 1], H=[0, 1]), ob['full'])
        self.assertEqual(p['joint'], (0,))
        self.assertEqual(p['opposite'], p['H'])
        c, changes = evaluate(dict(truth=[['CONTACT']*3, ['PENETRATION']*3]), ob, p['joint'])
        self.assertEqual(c['CONTACT_UNKNOWN'], 3)
        self.assertEqual(c['PENETRATION_REJECT'], 3)
        self.assertEqual(len(changes), 3)

import unittest

from experiments.E4_69_system import dynamic as d


class DynamicTests(unittest.TestCase):
    def setUp(self):
        self.rows = [dict(history='0', side='0', prefix='0', cost=str(c), mode='near'+str(c),
                          arm='near', resolved='unused') for c in d.audit.COSTS]
        self.k = (0, 0, 0)

    def test_blind_plan(self):
        plans = d.freeze(self.rows, {self.k}, {'near'})
        self.assertEqual(plans['near', 16][self.k], 'near16')
        for change in (dict(scene='fixed'), dict(mode='near4'), dict(arm='oracle')):
            bad = dict(self.rows[0], **change)
            with self.assertRaises(ValueError):
                d.freeze(self.rows + [bad], {self.k}, {'near'})

    def test_cost_and_eligibility(self):
        paid = {('fixed', self.k, 'near4'): dict(cost='4', carry='REJECT')}
        args = ([self.k, (1, 0, 0)], ['UNKNOWN', 'PASS'], 'fixed', {self.k: 'near4'})
        self.assertEqual(d.replay(*args, 4, paid, 'carry'), (['REJECT', 'PASS'], 4))
        with self.assertRaises(ValueError):
            d.replay(*args, 1, paid, 'carry')
        with self.assertRaises(ValueError):
            d.replay(*args[:3], {}, 4, paid, 'carry')

    def test_static_departure(self):
        rows = [dict(self.rows[0], scene=s, gap='.001', truth='CONTACT', initial='UNKNOWN',
                     v3='PASS', c17='PASS') for s in d.audit.SCENES]
        self.assertEqual(d.census(rows, {self.k})[1], {self.k})
        rows[0]['v3'] = 'REJECT'
        with self.assertRaises(ValueError):
            d.census(rows, {self.k})

    def test_transition(self):
        x = d.summarize(d.TRUTH, ['UNKNOWN', 'PASS', 'REJECT'], 4, {'base': ['PASS']*3})
        self.assertEqual(x['total_columns'], 1252)
        self.assertEqual(x['paired']['base']['PENETRATION']['PASS']['UNKNOWN'], 1)
        self.assertEqual(x['by_truth']['CONTACT']['REJECT'], 1)

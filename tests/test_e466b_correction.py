import unittest

import numpy as np

from experiments.E4_66B_correction.policy import schedule, witness, resolve
from wms.spatial import Body, EPS


class Correction(unittest.TestCase):
    def test_rank(self):
        v = ['PASS', 'UNKNOWN', 'REJECT', 'PASS', 'PASS', 'PASS']
        x = schedule(v, [.001, -1, -2, .03, .04, .08],
                     {'joint': np.array([1., 5., 4., 0., .3, .4])})
        self.assertEqual(x, {'gap': 0, 'length': 5, 'joint': 0, 'swap_joint': 4})

    def test_empty(self):
        self.assertEqual(schedule(['UNKNOWN']*6, np.full(6, np.nan), {}),
                         {'gap': -1, 'length': -1})

    def test_hold(self):
        v = ['PASS','UNKNOWN','REJECT','PASS']
        s = np.array([True, True, True, False])
        self.assertEqual(resolve(v,s,True).tolist(), ['UNKNOWN','UNKNOWN','REJECT','PASS'])
        self.assertEqual(resolve(v,s,False).tolist(), ['REJECT','UNKNOWN','REJECT','PASS'])

    def test_contact(self):
        p = np.array([[0.,0.,1.],[0.,.6,1.]])
        for gap, expected in [(0., -1), (-EPS/2,-1), (-2*EPS,0)]:
            self.assertEqual(witness(np.array([[0., .6+Body.radius+gap, 1.]]),p), expected)
        self.assertEqual(witness(np.empty((0,3)),p), -1)

    def test_measures(self):
        from experiments.E4_66B_correction.evaluate import evaluate_panel
        sample = dict(v3=['PASS']*6, physical=['CONTACT']*6, hit=[1,-1,-1,-1,-1,-1],
                      selected={'gap':0, 'length':2})
        truth = np.array([['PENETRATION','CONTACT','FREE','CONTACT','FREE','FREE']])
        metrics = evaluate_panel([sample],truth,truth=='PENETRATION',np.array([0]),False)
        self.assertEqual(metrics['metrics']['one_gap']['thin8_correct'],1)
        self.assertEqual(metrics['metrics']['one_length']['false_pass'],1)
        self.assertEqual(metrics['metrics']['all_hold']['thin8_correct'],0)
        self.assertAlmostEqual(metrics['uniform_danger'],1/6)

    def test_json_round_trip(self):
        import json
        scores = {'feedback': [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]}
        v = ['PASS']*6
        first = schedule(v, [0.]*6, {'feedback': np.asarray(scores['feedback'])})
        second = schedule(v, [0.]*6, json.loads(json.dumps(scores)))
        self.assertEqual(first, second)
        self.assertEqual(first['feedback'], 5)

import unittest

import numpy as np

from experiments.E2_10_action.contrast import proposal, sequence, decision


class ActionTests(unittest.TestCase):
    def test_menu(self):
        eye=np.array([.2,.2,1.])
        active=proposal(eye,'right','active')
        opposite=proposal(eye,'right','opposite')
        self.assertEqual(set(active)^set(opposite),{'left','right'})
        self.assertEqual(len(active),6)
        for mode,n in [('fan',7),('axis',2)]:
            groups=[proposal(eye,side,mode) for side in ('left','right')]
            self.assertEqual(len(groups[0]),n)
            for k,p in groups[0].items():
                np.testing.assert_array_equal(p,groups[1][k])
                np.testing.assert_array_equal(p[0],eye)

    def test_no_future_or_length_dependency(self):
        self.assertEqual(sequence(73,13),sequence(73,65)[:13])

    def test_intersection(self):
        def data():
            return {'active_vs':{k:{'normal':{'false_stop':{'ci95':[-.3,-.1]}},
                     'overall':{'miss':{'added':0},'false_stop':{'delta':-.1}}}
                     for k in ('base','axis','fan')}}
        x={'clean_arms':data(),'perturbed_arms':data()}
        self.assertEqual(decision(x)['outcome'],'SUPPORTED')
        x['clean_arms']['active_vs']['axis']['normal']['false_stop']['ci95']=[-.1,.1]
        self.assertEqual(decision(x)['outcome'],'INCONCLUSIVE')
        x['perturbed_arms']['active_vs']['fan']['overall']['miss']['added']=1
        self.assertEqual(decision(x)['outcome'],'REFUTED')

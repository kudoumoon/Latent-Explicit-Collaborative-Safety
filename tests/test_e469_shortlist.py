import unittest
from experiments.E4_69_system import shortlist as c


class SimpleControls(unittest.TestCase):
    def test_thresholds(self):
        result = c.offers(dict(H=.5,E=.49,opposite_H=.48),dict(length=.5,physical=.51))
        self.assertEqual({k for k,v in result.items() if v},{'either','raw_H','physical'})

    def test_first_and_paired(self):
        p = dict(cols=list(range(8)),z=[1.]*4+[3.]*4)
        q = dict(p,z=p['z'][::-1])
        self.assertEqual(c.select('first_arc',p,q).tolist(),[0,1,2,3])
        self.assertEqual(c.select('near_span',p,q).tolist(),[4,5,6,7])
        self.assertEqual(c.select('fixed0246',p,q).tolist(),[0,2,4,6])

    def test_late_precheck(self):
        step = dict(t=.47,q=.625,received=.495,ms=159,count=4,
                    state='UNKNOWN',more=False)
        item = dict(probe=step,trace=[step],paid=[dict(t=.47,q=.495,cols=list(range(4)))])
        self.assertTrue(c.costs({'future':{'arm':[item]}})['arm']['probe']['late'][0][-1])

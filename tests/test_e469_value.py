import unittest
import numpy as np
from experiments.E4_69_system.value import choose, bill


class ValueTest(unittest.TestCase):
    def test_breakeven(self):
        y = np.array([[2.,-.25],[2.,-.24],[-1.,0.]])
        self.assertEqual(choose(y,8).tolist(),[False,True,False])
        self.assertEqual(choose(y,0).tolist(),[True,True,False])

    def test_count_receipts(self):
        trace = [dict(count=12,state='UNKNOWN',q=.5,t=.375,ms=1.,contact=False)]
        paid = [dict(q=.37,t=.345,cols=list(range(4))),dict(q=.5,t=.375,cols=list(range(8)))]
        row = dict(status='UNKNOWN',paid=12,q=.5,contact=0)
        self.assertEqual(bill(dict(trace=trace,paid=paid,probe=dict(forced=False)),row),[12,2,0])

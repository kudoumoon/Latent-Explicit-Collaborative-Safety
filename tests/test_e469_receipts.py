import unittest
from experiments.E4_69_system.receipts import timing


class TestReceipt(unittest.TestCase):
    def test_independent_cutoff(self):
        probe = dict(t=.345, q=.5, received=.370, count=4, ms=26., state='UNKNOWN',more=False)
        log = dict(probe=probe,trace=[probe],paid=[dict(t=.345,q=.370,cols=list(range(4)))])
        self.assertEqual(list(timing(log)),[('probe',4,26.,True)])
        probe['ms'] = 1.
        log['paid'].append(dict(t=.375,q=.5,cols=list(range(8))))
        log['trace'] = [dict(t=.375,q=.5,count=12,ms=2.)]
        self.assertEqual(len(list(timing(log))),2)

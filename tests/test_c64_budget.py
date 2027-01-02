import unittest

import numpy as np

from wms.action_budget import prioritize, priority, probe


class Budget(unittest.TestCase):
    def test_budget(self):
        w = np.arange(624,dtype=float)
        for core in ([],list(range(32))):
            for p in (0.,.0625,.51,1.):
                cols,h,q,b = prioritize(core,p,w,99)
                self.assertEqual(len(set(cols)),len(core)+8)
                self.assertTrue(b)
                self.assertEqual(len(h),min(7,q))
                self.assertEqual(q,int(8*p+.5))
                self.assertEqual(cols[len(core)],99)
                self.assertEqual(h,list(range(623,623-len(h),-1)))
        self.assertFalse(prioritize(list(range(32)),1.,w,0)[-1])
        self.assertFalse(prioritize([],1.,w*0)[1])
        for p in (np.nan,-.01,1.0001):
            with self.assertRaises(ValueError):
                prioritize([],p,w)

    def test_priority(self):
        allow = np.ones((2,3),bool)
        p = allow.astype(float)
        self.assertEqual(priority(p,allow),(0,2))
        allow[0,2] = False
        self.assertEqual(priority(p,allow),(1,2))
        self.assertIsNone(priority(p,allow & False))

    def test_payment(self):
        for parity in (0,1):
            def fetch(batch):
                return int(0 in batch)
            paid = probe(fetch,True,parity)
            self.assertEqual(len(paid),1+parity)
            self.assertEqual(paid[-1][1],1)
            self.assertEqual(probe(fetch,False,parity),[((0,1),1)])
            self.assertEqual(probe(fetch,False,parity,half_only=True),[((parity,),1-parity)])
        with self.assertRaises(ValueError):
            probe(lambda batch: -1,True,1)

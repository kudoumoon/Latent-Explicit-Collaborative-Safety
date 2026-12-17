import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'experiments/E2_05_retention'))
from stats_k import interval,compare


class PairedTests(unittest.TestCase):
    def test_adjusted(self):
        self.assertAlmostEqual(interval(0,60)[1],1-.0125**(1/60))
        self.assertTrue(interval(0,60)[1]<.1<interval(1,60)[1])
        self.assertTrue(interval(12,60)[0]<.1<interval(13,60)[0])

    def test_trade(self):
        a,b={},{}
        def add(key,ref,offer):
            a[key]=dict(reference=ref,offered=offer,truth='PENETRATION' if ref<-.001 else 'FREE',decision='UNKNOWN')
            b[key]=dict(a[key],decision='PASS')
        add(0,-.005,False)
        self.assertEqual(compare(a,b)['hit'],0)
        add(1,-.01,False)
        add(2,.2,False)
        add(3,.2,False)
        self.assertEqual(compare(a,b)['hit'],1)
        add(4,.3,False)
        self.assertEqual(compare(a,b)['hit'],0)
        add(4,-.02,True)
        self.assertEqual(compare(a,b)['hit'],1)
        add(3,.2,True)
        self.assertEqual(compare(a,b)['hit'],0)
        add(3,.2,False)
        a[4],b[4]=b[4],a[4]
        self.assertEqual(compare(a,b)['hit'],0)

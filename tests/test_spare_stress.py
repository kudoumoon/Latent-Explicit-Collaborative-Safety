import sys
from pathlib import Path
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'experiments/E2_06_spare'))
import stress


class SpareStress(unittest.TestCase):
    def test_threshold(self):
        for k,label in [(0,'REFUTED'),(10,'INCONCLUSIVE'),(11,'SUPPORTED')]:
            clusters = [dict(event=int(i<k)) for i in range(100)]
            self.assertEqual(stress.hypothesis(clusters,True)['SPARE']['outcome'],label)

    def test_timing_and_restoration(self):
        import numpy as np
        from wms.evidence import Scan
        s = Scan(np.empty(0,int),np.empty(0,int),np.empty((0,2)),np.zeros(2),0)
        rows,_ = stress.measured([s],'spread')
        self.assertEqual(len(rows),13)
        self.assertTrue(all(r['ns']>0 and r['decision']=='UNKNOWN' for r in rows))
        self.assertIs(stress.spare.query,stress.query)

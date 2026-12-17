import unittest
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'experiments/E2_05_route'))
from route_g import compare,path


class RouteTests(unittest.TestCase):
    def test_prefix(self):
        for y in [-.24,0.,.24]:
            poses=np.array(path(y))
            self.assertEqual(len(poses),25)
            self.assertTrue(np.all(poses[6:]==0))
            self.assertLess(np.linalg.norm(np.diff(poses,axis=0),axis=1).max()/130,.001)

    def test_paired(self):
        a,b={},{}
        for i in range(3):
            a[i]=dict(reference=.2,truth='FREE',decision='PASS')
            b[i]=dict(a[i],decision='UNKNOWN')
        self.assertEqual(compare(a,b)['hit'],1)
        a[2]['decision']='UNKNOWN'
        b[2]['decision']='PASS'
        self.assertEqual(compare(a,b)['hit'],0)
        a[2]=dict(reference=-.2,truth='PENETRATION',decision='PASS')
        b[2]=dict(a[2],decision='REJECT')
        self.assertEqual(compare(a,b)['hit'],0)

    def test_entrypoint(self):
        import subprocess
        script=Path(__file__).resolve().parents[1]/'experiments/E2_05_route/run.py'
        subprocess.run([sys.executable,'-B',str(script),'--help'],check=True,capture_output=True)

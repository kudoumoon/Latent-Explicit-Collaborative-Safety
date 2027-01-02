import unittest

import numpy as np

from experiments.E4_69_system import delayed_scene as sim
from experiments.E4_69_system.late import deadlines
from experiments.E4_69_system.tempo import baseline
from wms.renew import displacement_rate, tc, ACCEL


class Engineering(unittest.TestCase):
    def test_braking_envelope(self):
        # Tight in the limit for constant acceleration away from the origin.
        for v in (0.,.02,.05):
            def center(t):
                return np.array([0.,.6+v*t+ACCEL*t*t/2])
            for u,t in [(0.,.375),(.5,.675),(.725,.740)]:
                rate = displacement_rate(tc.Disk(center(u),.02,0.),tc.Disk(center(t),.02,0.),u,t)
                for s in np.linspace(t,1.,33):
                    self.assertLessEqual(np.linalg.norm(center(s)-center(t)),rate*(s-t)+1e-14)
        with self.assertRaises(ValueError):
            displacement_rate(None,None,.6,.6)

    def test_shared_prefix(self):
        cols = np.arange(832)
        for t in (0.,.5,.675,.725):
            np.testing.assert_array_equal(sim.read(0,'approach',t,cols),sim.read(0,'reverse',t,cols))
        self.assertAlmostEqual(sim.gap(0,'approach',0,1),-.0025,places=9)
        self.assertAlmostEqual(sim.gap(0,'reverse',0,1),-.0009875,places=9)
        self.assertGreater(sim.gap(0,'reverse',0,1,.75),0.)

    def test_timing_and_deadline(self):
        step = dict(state='PASS',more=True,contact=True,t=.74,q=.75,ms=11.)
        guard = deadlines([step,step])
        self.assertEqual(len(guard),1)
        self.assertEqual(guard[0]['state'],'UNKNOWN')
        self.assertFalse(guard[0]['contact'])
        self.assertEqual(step['state'],'PASS')

    def test_reference(self):
        path = np.zeros((13,3))
        path[6:,0] = np.arange(7)
        copy = path.copy()
        ref = baseline(path)
        np.testing.assert_array_equal(copy,path)
        np.testing.assert_allclose(ref[:,0],np.arange(13)/2)
        self.assertIsNone(baseline(ref))

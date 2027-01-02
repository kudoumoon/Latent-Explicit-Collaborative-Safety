from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from experiments.E4_69_system import touch as c


def receipt(mode):
    paid, trace = [], []
    times = [.5, .725, .74]
    deadlines = [.625, .735, .75]
    for j, n in enumerate(c.PACKETS[mode]):
        packet = dict(t=times[j], q=deadlines[j])
        paid.append(dict(**packet, cols=list(range(n)), z=[1.] * n))
        trace.append(dict(**packet, count=n, ms=1., forced=False, contact=False,
                          state='UNKNOWN', next_q=deadlines[j + 1] if j < 2 else None))
    return dict(paid=paid, trace=trace, probe=None)


def fixture():
    return SimpleNamespace(axes=np.eye(2), centers=np.diag([.816, .816]),
                           radii=np.full(2, .016))


class TouchTest(unittest.TestCase):
    def test_fork_and_boundary(self):
        for tau in (.725, .74, .75, .974, .976):
            for t in (0., .5, .725, tau):
                self.assertEqual(c.inward(t, tau), c.inward(t, 1.))
        self.assertAlmostEqual(c.inward(1., .74), .0023395)
        self.assertAlmostEqual(c.inward(1., .75), .0022375)
        self.assertAlmostEqual(c.inward(1., 1.), .0009875)
        self.assertAlmostEqual(c.inward(1., c.boundary()), c.EPS)
        self.assertGreater(c.inward(1., .974), c.EPS)
        self.assertLess(c.inward(1., .976), c.EPS)
        with self.assertRaises(ValueError):
            c.inward(1., .724)

    def test_geometry_rejects_bad_registration_and_interference(self):
        world = fixture()
        bound = c.geometry(world, [0, 1], 0, .6)
        self.assertAlmostEqual(bound['brake_lower_m'], .0725)
        world.centers[0, 1] += .00001
        with self.assertRaisesRegex(ValueError, 'registration'):
            c.geometry(world, [0, 1], 0, .6)
        world = fixture()
        world.centers[1] = [.32, .01]
        with self.assertRaisesRegex(ValueError, 'opposite'):
            c.geometry(world, [0, 1], 0, .6)

    def test_receipt_rejects_lateness(self):
        r = receipt('arc')
        self.assertEqual(c.validate_receipt('arc', r), r['paid'])
        r['trace'][2]['ms'] = 11.
        with self.assertRaisesRegex(ValueError, 'deadline'):
            c.validate_receipt('arc', r)

    def test_six_templates_on_same_rays(self):
        def read(i, branch, t, cols):
            angle = c.sim.sensor.THETA[cols]
            distance = 1. if branch == 'reverse' or t <= .725 else 1.000001
            return c.sim.sensor.CAMERA + distance * np.c_[np.sin(angle), np.cos(angle)]

        records = {m: receipt(m) for m in c.PACKETS}
        with patch.object(c.sim.sensor, '_history', return_value=(fixture(), [0, 1])), \
                patch.object(c.sim, 'gap', side_effect=[-.0009875, .074]), \
                patch.object(c.sim, 'read', side_effect=read):
            result = c.audit([0, 0, 1], records)
            self.assertEqual([len(x) for x in result['scans']['arc']['separated']], [0, 5])
            self.assertTrue(result['forks']['paid']['penetration'])
            self.assertFalse(result['forks']['after']['penetration'])
            records['arc']['paid'][-1]['z'][0] += 2 * c.ERROR
            with self.assertRaisesRegex(ValueError, 'error ball'):
                c.audit([0, 0, 1], records)

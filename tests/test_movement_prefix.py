"""Holding other operators fixed, selection at acquisition differs from eviction."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
from e19_movement_prefix import apply, eligible, Memory, Scan, MODES, PAD


class SelectionTests(unittest.TestCase):
    def test_camera_flip(self):
        maps={name:Memory() for name in MODES}
        points=np.array([[1.,0.]])
        scan=Scan(np.array([],int),np.array([20000]),points,np.zeros(2),0)
        empty=Scan(np.array([],int),np.array([],int),np.empty((0,2)),np.zeros(2),1)
        for name,m in maps.items():
            apply(m,scan,np.array([1.,0.]),name)
            self.assertEqual(len(m.cells),1)
            apply(m,empty,np.array([-1.,0.]),name)
            self.assertEqual(len(m.cells),int(name!='retain_tube'))
        np.testing.assert_array_equal(scan.points,[[1.,0.]])

    def test_border(self):
        p=np.array([[0.,1.251+PAD],[0.,1.251+PAD+1e-7]])
        for name in ('write_sphere','retain_sphere'):
            self.assertEqual(eligible(p,np.zeros(2),np.array([0.,1.]),name).tolist(),[True,False])
        with self.assertRaises(ValueError):
            apply(None,None,None,'invalid')

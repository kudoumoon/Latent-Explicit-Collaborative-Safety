"""Synthetic geometric bounds. No claim that a physically sensed mask is complete."""
import unittest
import numpy as np

from scripts.e19_movement_query import ANGLES, GRID, Memory, evaluate, select, squared, D


class QueryFootprintTests(unittest.TestCase):
    def test_boundary_loss(self):
        # 45-degree trajectory. Cell centre outside the tube, point just inside.
        m = Memory()
        m.xy = np.array([[.024, .376]])
        m.cells = np.flatnonzero((GRID[:,0]==0.) & (GRID[:,1]==.4))
        m.ot = np.array([1],np.int32)
        # Artificial complete mask isolates the geometric subroutine.
        m.free = np.arange(len(GRID))
        self.assertEqual(evaluate(m,45,None)[0],'REJECT')
        self.assertEqual(evaluate(m,45,select(45,'unpadded'))[0],'PASS')
        for k in ('sphere','tube'):
            self.assertEqual(evaluate(m,45,select(45,k)),evaluate(m,45,None))
        m.free = np.array([],int)
        self.assertEqual(evaluate(m,45,select(45,'unpadded'))[0],'UNKNOWN')

    def test_grid_corners_inclusion(self):
        for angle in ANGLES:
            for name in ('sphere','tube'):
                excluded = np.ones(len(GRID),bool)
                excluded[select(angle,name)] = False
                for x in (-.025,.025):
                    for y in (-.025,.025):
                        self.assertGreater(squared(GRID[excluded]+[x,y],D[angle]).min(),.251**2)

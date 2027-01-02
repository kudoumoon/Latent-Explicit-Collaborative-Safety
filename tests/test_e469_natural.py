import unittest
import numpy as np

from experiments.E4_69_system.natural_fit import camera, locks
from experiments.E4_69_system.natural_score import grids, reversal
from experiments.E4_69_system.residential_score import quota, paired, metrics
from experiments.E4_69_system.natural_joint import queue


class Household(unittest.TestCase):
    def setUp(self):
        self.rows = [dict(protocol='equal_motion',panel=1,history=h,digest=str(i),
                          roles=[a+h for a in order],lock=h,groups=[h]*5)
                     for i,(h,order) in enumerate([('U','BA'),('V','AB')])]
        self.xy = np.zeros((2,2,13,2))
        self.xy[0,1,-1,0] = self.xy[1,0,-1,0] = 1
        self.clock = np.tile(np.arange(13)/12,(2,1))

    def test_sensor_join(self):
        pose = np.tile(np.eye(4),(2,49,1,1))
        ax = np.array([[1,0,0],[0,0,1],[0,-1,0]])
        aux = dict(axis=np.stack([ax,ax]))
        aux.update({'0':pose[0], '1':pose[1]})
        order = [[r['history'],r['digest'],r['roles']] for r in self.rows]
        x = camera(dict(path=self.xy,pose=pose), self.rows, aux, order)
        np.testing.assert_array_equal(x['path'][0,1,-1],[1,0,0])
        with self.assertRaises(ValueError):
            camera(dict(path=self.xy,pose=pose), self.rows, aux, order[::-1])

    def test_association(self):
        self.assertEqual(set(locks(self.rows)),{0,1})
        self.rows[1]['groups'][2] = 'U'
        with self.assertRaises(ValueError):
            locks(self.rows)

    def test_reversal_without_slot_shortcut(self):
        cells = grids(self.rows,self.xy,self.clock)
        y = np.array([[0,1],[0,1]],bool)
        self.assertEqual(reversal(y.astype(float), y, cells)['all_four_ranks'],1)
        self.assertEqual(reversal(np.ones_like(y,float),y,cells)['both_histories'],0)
        self.xy[0,0,2,1] += .1
        with self.assertRaises(ValueError):
            grids(self.rows,self.xy,self.clock)

    def test_equal_cost(self):
        y, score = np.array([1,0,0,0],bool), np.array([.6,.6,.3,0])
        fold = np.zeros(4)
        self.assertEqual(quota(y,score,fold,.25), [1,.5])
        tables = {'novel_'+key:y[:,None] for key in ('source','sync')}
        tables.update({'known_'+key:np.zeros((4,1),bool) for key in ('source','sync')})
        paid = queue(score,fold,y,np.zeros((4,1),int),np.zeros((4,3,1,139)),tables,1)
        self.assertEqual((paid['valid'],paid['points'],paid['dangers']),(0,417,.5))

    def test_paired_and_contact(self):
        y = np.array([1,1,0,0],bool)
        s = np.array([.2,.8,.1,.6])
        prev = np.array([.9,.3,.2,.3])
        r = paired(y,s,prev,np.arange(4))
        self.assertEqual((r['added_tp'],r['lost_tp']),(1,1))
        r = metrics(y,np.array([0,0,0,1],bool),s,np.arange(4))
        self.assertEqual((r['miss'],r['contact_fp'],r['free_fp']),(1,1,0))
        with self.assertRaises(ValueError):
            metrics(y,y,s,np.arange(4))

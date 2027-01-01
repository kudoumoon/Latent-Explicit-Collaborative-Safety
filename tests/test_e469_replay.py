import unittest

import numpy as np

from experiments.E4_69_system.score import cost, summary


class TestC1(unittest.TestCase):
    def test_missing_never_counts_as_a_negative(self):
        rows = [dict(group=0, history=i//2, action=i%2, truth=y, p=p) for i,(p,y) in
                enumerate(zip((.8,.1,.2,None), ('BLOCK','FREE','FREE','BLOCK')))]
        record = summary(rows, 'p')
        self.assertEqual((record['missing'],record['tp'],record['tn']), (1,1,2))
        self.assertEqual(record.get('fn',0), 0)
        self.assertEqual(record['action_na'], 1)
        rows[-1]['p'] = .2
        self.assertEqual(summary(rows,'p')['action_tie'], 1)
        rows[-1]['p'] = .7
        self.assertEqual(summary(rows,'p')['all_correct'], 1)
        with self.assertRaises(ValueError):
            summary(rows[::-1],'p')

    def test_new_pixels(self):
        reply = dict(frame=33, pixels=[[6,6],[6,7],[7,6],[7,7]])
        self.assertEqual(cost([reply,reply]), 3)
        self.assertEqual(cost([reply,dict(reply,frame=30)]), 6)
        self.assertEqual(cost([]), 0)

    def test_sparse_warp(self):
        from experiments.E4_69_system.prepare import project_centres
        camera = np.broadcast_to(np.eye(4), (49,4,4)).copy()
        k = np.array([[300.,0,311.5],[0,300.,179.5],[0,0,1.]])
        z = np.ones((49,30,52))
        np.testing.assert_array_equal(project_centres(z,k,camera),z)
        camera[24,:3,:3] = np.diag([-1.,1.,-1.])
        a = project_centres(z,k,camera)
        self.assertFalse(a[24].any())
        self.assertTrue(a[25:].all())
        camera[24,0,3] = .05
        with self.assertRaisesRegex(ValueError,'translation'):
            project_centres(z,k,camera)

    def test_geometry_parity(self):
        from experiments.E4_69_system.reader import public_input, edges, t
        r = dict(pose=np.broadcast_to(np.eye(4), (49,4,4)), z=np.ones((49,30,52)),
                 k=np.array([[300.,0,311.5],[0,300.,179.5],[0,0,1.]]),
                 action=np.array([.1,0.,.8]), basis=np.eye(3)[:,[0,2]])
        with self.assertRaises(ValueError):
            public_input(dict(r, truth='BLOCK'))
        p = public_input(r)
        bank = t.sf.tb.build(p,'cpu')
        np.testing.assert_allclose(bank.plane[0].numpy(),np.diag([1.,0.,1.]),atol=1e-6)
        alt = public_input(dict(r,basis=-r['basis'][:,::-1]))
        np.testing.assert_allclose(t.tb.stable(alt)[:,0],t.tb.stable(p)[:,0],atol=1e-9)
        obs = edges(p,bank)
        self.assertEqual(tuple(obs.visibility.shape), (1,3,1560,225))
        self.assertTrue(obs.visibility.any(-1).all())
        self.assertTrue((obs.offset[0,:,100,112]==0).all())

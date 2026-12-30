import unittest

import numpy as np

from experiments.E4_68M_relations import ray_motion as r, ray_score


def scene():
    z = (1.+.01*(48.-np.arange(49)))[None,:,None,None]*np.ones((1,49,30,52))
    return dict(z=z, valid=z>0, k=np.array([[[300,0,312],[0,300,180],[0,0,1]]], float),
                pose=np.tile(np.eye(4),(1,49,1,1)), action=np.diag([1.,0.,1.])[None])


class Flow(unittest.TestCase):
    def test_parallel_wall(self):
        v = r.estimate(scene())
        for arm in ('normal','late_normal'):
            self.assertTrue(v.mask[arm].all())
            d = v.motion[arm]
            np.testing.assert_allclose(d[..., :2], 0., atol=1.e-8)
            np.testing.assert_allclose(d[0,:,:,2], np.broadcast_to(
                np.array([.24,.12,.06])[:,None],(3,1560)), atol=1.e-8)
        self.assertGreater(np.abs(v.motion['ray'][...,0]).max(), .1)

    def test_independent_windows(self):
        data = scene()
        data['valid'][0,24,1,2] = False
        data['z'][0,24,1,2] = 0
        data['valid'][0,46,2,3] = False
        data['z'][0,46,2,3] = 0
        v = r.estimate(data)
        self.assertEqual(v.mask['normal'][0,[54,107]].tolist(), [False,True])
        self.assertEqual(v.mask['late_normal'][0,[54,107]].tolist(), [True,False])

    def test_incomplete_patch_and_pose_guard(self):
        data = scene()
        data['valid'][0,-1,0,1] = False
        data['z'][0,-1,0,1] = 0.
        v = r.estimate(data)
        self.assertFalse(v.normal_valid[0,0])
        self.assertTrue(v.valid[0,0])
        data['pose'][0,42,0,3] = .01
        with self.assertRaisesRegex(ValueError, 'stationary'):
            r.estimate(data)

    def test_truth_is_not_a_selector_for_public_scores(self):
        data = scene()
        data = {k: np.repeat(v, 3, axis=0) for k,v in data.items()}
        data['action'] = np.tile(data['action'], (1,12,1))[:,:34]
        v = r.estimate(data)
        mask = v.valid.copy()
        mask[:,1:] = False
        past = np.repeat(v.point[:,None], 3, axis=1)
        past[0,0,0,2] -= .03
        code = np.zeros((3,34),int)
        code[0,0] = 2
        counts, result, ledger = ray_score.report(v, mask, past, code, code<0, np.zeros(3))
        self.assertEqual(counts['moving'],1)
        self.assertEqual(result['late_ray_teacher']['available_centres'],3)
        self.assertTrue((ledger['late_ray_teacher_pick']==0).all())
        self.assertTrue((ledger['late_ray_all_pick']!=0).any())

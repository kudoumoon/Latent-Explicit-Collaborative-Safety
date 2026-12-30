import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from experiments.E4_68G_relations.surface import View
from experiments.E4_68M_relations import material_fit as m


class MaterialTrain(unittest.TestCase):
    def test_small_fit_readout_and_no_test_labels(self):
        torch.manual_seed(21)
        b, t, n = 9, 5, 13
        obs = torch.randn(b,t,n,16)
        index = torch.arange(n)[None,None,:,None].expand(b,t,-1,1)
        x = (obs, index, torch.ones_like(index).float())
        bank = torch.randn(b,t,n,8)
        xyz = torch.randn(b,t,n,3)
        valid = torch.ones((b,t,n), dtype=torch.bool)
        plane = torch.diag(torch.tensor([1.,1.,0.])).repeat(b,1,1)
        actions = torch.eye(3).repeat(b,1,1)@plane
        measured = View(xyz, valid, plane, actions, torch.zeros(b,3))
        tr = np.r_[0:3,6:9]
        te = np.r_[3:6]
        mask = np.zeros((b,n), dtype=bool)
        mask[:,:2] = True
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            past = np.ones((b,3,n,3))
            past[te] = np.nan
            np.savez(path/'material.npz', past=past, mask=mask)
            (path/'done.json').write_text(json.dumps({'files':{'material.npz':m.f.sha(path/'material.npz')}}))
            targets = m.supervision(path, measured, tr)
            self.assertEqual(targets[2].shape, (6,3,n,3))
            torch.testing.assert_close(targets[2][:,0], 1.-xyz[tr,-1])
        model = m.Material('material', channels=8)
        net, trace = m.train(model, x, bank, tr, targets, [(tr, None)])
        self.assertEqual(len(trace), 1)
        a = m.predict(net,x,bank,tr,measured)
        c = m.predict(net,x,bank,te,measured)
        fixed = torch.zeros(3,3)
        for mode in ('moving','static'):
            law, val = m.infer(a, c, mode, np.arange(18).reshape(6,3)%4, fixed)
            self.assertEqual(tuple(val['risk'].shape), (3,3))
            torch.testing.assert_close(val['state'][...,1]+val['state'][...,3], fixed.sigmoid())
            torch.testing.assert_close(val['state'][...,2]+val['state'][...,3], val['active'])
            self.assertTrue((law['weight'] >= 0.).all())
            self.assertEqual(bool(val['motion'].any()), mode=='moving')

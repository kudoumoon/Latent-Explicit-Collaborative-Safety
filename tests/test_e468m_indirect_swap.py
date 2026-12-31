import unittest

import numpy as np

from experiments.E4_68M_relations.indirect_swap import intervention, tally


class FrozenIntervention(unittest.TestCase):
    def test_only_selected_descriptor_moves(self):
        action = np.square(np.subtract.outer([0., 1., 1.], [0., 1., 1.]))
        token = np.square(np.subtract.outer([0., 2., 3.], [0., 2., 3.]))
        data = dict(a=action, h=token)
        weights = dict(t_scales=[1.,1.], t_prior=0., t_coef=np.ones(1))
        def edit(key, src, dest):
            return intervention(data,['a','h'],key,np.array(src), np.array(dest),
                                np.array([0]),weights,'t')
        np.testing.assert_allclose(edit('h',[2,1],[1,2]),np.exp([-5.,-2.5]))
        np.testing.assert_allclose(edit('a',[2,1],[1,2]),np.exp([-2.5,-5.]))
        self.assertEqual(len(edit('h',[],[])),0)

    def test_component_counts(self):
        before,after = np.array([1.,-1.,2.,0.]),np.array([0.,1.,-1.,-2.])
        mask = np.ones(4,dtype=bool)
        result = tally(before,after,mask,np.arange(4),np.array([0,0,1,2]))
        self.assertEqual(result['component'],[1,2,0])
        self.assertEqual(result['history'],[2,1,1])
        self.assertIsNone(tally(before,after,~mask,np.arange(4),np.arange(4))['margin_loss'])

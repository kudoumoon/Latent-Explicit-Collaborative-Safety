import unittest

import numpy as np

from experiments.E4_68M_relations.path_scope import paired


class PathScope(unittest.TestCase):
    def test_local_is_not_global(self):
        left = np.zeros((3,2,5),bool)
        right = np.zeros_like(left)
        common = np.ones_like(left)
        common[2] = False
        left[:,0,0] = True
        right[:,1] = True
        right[1,1,1] = False
        out = paired(left,right,common)
        self.assertEqual(out['global_same'].tolist(),[False,False,False])
        self.assertEqual(out['global_split'].tolist(),[False,True,False])
        self.assertEqual(out['site_same'].tolist(),[True,True,False])
        self.assertEqual(out['site_split'].tolist(),[False,True,False])
        self.assertEqual(out['missing'].tolist(),[False,False,True])

    def test_partial_coverage_is_not_negative(self):
        left = np.zeros((1,2,5),bool)
        common = np.zeros_like(left)
        common[:,0,:2] = True
        out = paired(~left,~left,common)
        self.assertTrue(out['unavoidable_legal'].item())
        self.assertFalse(out['site_split'].item())
        self.assertFalse(out['global_split'].item())

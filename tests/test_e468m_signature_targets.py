import unittest
import numpy as np

from experiments.E4_68M_relations import signature_targets as s


class Signatures(unittest.TestCase):
    def test_joint_constraint(self):
        paths = np.array([[[1,0],[0,1]]],bool)
        avail = np.ones((1,2),bool)
        result = s.signature(paths,avail,np.array([[1,1]]))
        self.assertFalse(result['impossible'].any())
        self.assertFalse(result['feasible'].any())
        masked = s.signature(paths,avail,np.array([[1,-1]]))
        np.testing.assert_array_equal(masked['feasible'],[[True,False]])
        self.assertFalse(masked['multiple'].any())

    def test_missing_and_multivalued(self):
        paths = np.array([[[1,0],[0,1]], [[1,0],[1,0]]],bool)
        avail = np.array([[1,1],[1,0]],bool)
        result = s.signature(paths,avail,np.array([[-1,-1], [0,1]]))
        np.testing.assert_array_equal(result['multiple'],[True,False])
        np.testing.assert_array_equal(result['impossible'][1],[True,False])

    def test_target_excludes_both_boundaries(self):
        m = np.array([[True,True,True,True,False]])
        x = np.array([[[-.001,.001,-.002,.002,np.nan]]])
        np.testing.assert_array_equal(s.target(m,x,x),[[[-1,-1,1,0,-1]]])

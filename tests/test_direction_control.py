import sys
from pathlib import Path
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from e205_direction_control import comparator


class DirectionTests(unittest.TestCase):
    def test_camera_reflection(self):
        axis=np.array([0.,1.])
        prev=np.array([.6,.8])
        np.testing.assert_allclose(comparator(prev,axis,'REFLECT_PLUS'),[-.6,.8])
        np.testing.assert_allclose(comparator(prev,axis,'INITIAL_PLUS'),axis)
        np.testing.assert_allclose(comparator(prev,axis,'PREVIOUS_PLUS'),prev)

from dataclasses import replace
import unittest

from experiments.E4_27_binding.capacity import GIB, State
from scripts.goal_gpu import eligible, protect


class AdmissionTests(unittest.TestCase):
    def test_idle_only(self):
        slot = State('GPU-test', 43*GIB, 0, 0, ())
        self.assertTrue(eligible(slot))
        self.assertFalse(eligible(replace(slot, free=41*GIB)))
        shared = replace(slot, peers=((123, 1234, 'S', 14*GIB),), free=30*GIB)
        self.assertTrue(eligible(shared))
        for change in (dict(free=29*GIB), dict(sm=1), dict(engine=1),
                       dict(peers=((123, 1234, 'R', 14*GIB),))):
            self.assertFalse(eligible(replace(shared, **change)))

    def test_guard(self):
        slot = State('GPU-test', 32*GIB, 0, 0, ((1, 2, 'S', 16*GIB),))
        protect(slot, replace(slot, sm=100, owned=22*GIB, free=8*GIB))
        for change in (dict(free=7*GIB-1), dict(owned=22*GIB+1), dict(peers=()),
                       dict(peers=((1, 2, 'R', 16*GIB),)), dict(uuid='GPU-different'),
                       dict(peers=((1, 3, 'S', 16*GIB),))):
            with self.assertRaises(RuntimeError):
                protect(slot, replace(slot, **change))

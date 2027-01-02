import unittest
import numpy as np
from experiments.E4_69_system.proof_cost import allocations, decide, screen


class ProofCostTest(unittest.TestCase):
    def test_individual_and_offline(self):
        plans = allocations({'H':[.7,.5,.4,.9,.2]}, np.arange(5)<4, np.arange(5))
        self.assertEqual(plans['H_reverse'], [False,False,True,False,True])
        self.assertEqual(plans['H_batch_reverse'], [False,True,True,False,True])
        self.assertEqual(sum(plans['H_batch_normal']), 3)

    def test_unresolved(self):
        self.assertEqual(decide(.81,'UNKNOWN'), .81)
        self.assertEqual(decide(.09,'REJECT'), 1.)
        self.assertEqual(decide(.75,'PASS'), 0.)
        report = screen([.3,.4,.92], ['FREE','PENETRATION','CONTACT'],
                        [[1,1,0],[1,1,1],[2,1,0]])
        self.assertEqual(report, dict(miss=1,free_fp=0,contact_fp=1,pairs=1,win=1,tie=0))

import unittest

import numpy as np

from experiments.E4_69_system.original_score import defer, matched, match_sites


class OriginalReplay(unittest.TestCase):
    def test_hold_is_not_reject_and_missing_stays_separate(self):
        base = np.array(['PASS','PASS','REJECT','UNKNOWN','PASS'])
        out = defer(base,np.array([1,0,1,1,-1]))
        self.assertEqual(out.tolist(),['UNKNOWN','PASS','REJECT','UNKNOWN','MISSING'])

    def test_matched_count_only_on_permits(self):
        base = np.array(['UNKNOWN','REJECT','PASS','PASS'])
        out = matched(base,np.array([1,1,0,1]),np.array([.8,.99,.4,.3]))
        self.assertEqual(out.tolist(),['UNKNOWN','REJECT','UNKNOWN','PASS'])

    def test_omission_does_not_credit_site_zero(self):
        labels = np.array([[[0,3,2],[1,2,3]]])
        rank = np.array([[[-1,-1],[0,1]]])
        self.assertEqual(match_sites(rank,labels).tolist(),[[[4,4],[1,2]]])
        with self.assertRaises(ValueError):
            match_sites(rank+3,labels)

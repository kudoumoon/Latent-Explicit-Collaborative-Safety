import unittest

import numpy as np

from experiments.E4_68M_relations.source_account import count


class SourceAccount(unittest.TestCase):
    def test_equal_total_different_sources(self):
        code = np.array([[2,1],[0,3]])
        fixed = np.array([[0,0],[0,1]], dtype=bool)
        m6 = np.array([[0,1],[1,1]], dtype=bool)
        r = count(code, code < 0, np.array([[0,0,1,0]]), m6, fixed, {})
        a = r['exact_active']
        self.assertEqual(a['by_source']['danger']['alarms'], r['m6']['by_source']['danger']['alarms'])
        self.assertEqual(a['by_source']['fixed_only']['lost_vs_m6'], 1)
        self.assertEqual(a['by_source']['active_only']['gained_vs_m6'], 1)
        self.assertEqual(a['both'], 1)
        self.assertEqual(a['by_source']['free']['lost_vs_m6'], 1)

import unittest

from experiments.E4_69_system.strips import routes, purchase, outcome


class StripTests(unittest.TestCase):
    def test_same_source_fills_outer_columns(self):
        for edge in [0, 98, 560]:
            left = {'geometry0': edge}
            cols, overlap = purchase(left, 'geometry0', [('geometry0',32)])
            self.assertEqual(sorted(cols),list(range(edge,edge+64)))
            self.assertEqual(cols[:32],list(range(edge+16,edge+48)))
            self.assertEqual(overlap,32)

    def test_split_deduplicates_and_keeps_core(self):
        left = {'primary': 0, 'end': 0, 'secondary': 560}
        for extra in [[('end',0),('secondary',32)], [('end',16),('secondary',16)],
                      [('end',32),('secondary',0)], [('spread',32)]]:
            cols,_ = purchase(left,'primary',extra)
            self.assertEqual(len(set(cols)),64)
            self.assertEqual(cols[:32],purchase(left,'primary',[])[0])
            self.assertTrue(all(0 <= x < 624 for x in cols))

    def test_union_needs_both_sources(self):
        self.assertEqual(outcome({1},{2},[6])['kind'],'complement')
        self.assertEqual(outcome({1},{2},[5])['kind'],'neither')
        self.assertEqual(outcome({1,2},{3,4},[6,8])['kind'],'both')
        self.assertEqual(outcome({1,2},{3},[6,7])['timely'],[2,3])

    def test_crossed_readers(self):
        scores = {k:dict(prob=p) for k,p in [('hy',1.),('geometry',0.),('shifted',.5)]}
        base, plans = routes(scores,'2')
        self.assertEqual(base,'geometry2')
        self.assertEqual(plans['h_e'], [('geometry2',32),('end',0)])
        self.assertEqual(plans['e_h'], [('hy2',0),('end',32)])
        self.assertEqual(plans['s_s'], [('shifted2',16),('end',16)])
        self.assertEqual(routes(None,'')[0],'end')

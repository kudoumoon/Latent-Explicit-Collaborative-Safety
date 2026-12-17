import unittest

from experiments.E4_25_pairs.pairs import candidates, group, select


def item(i, d=None, missing=None, required=None):
    return dict(candidate=i, decision='UNKNOWN', dense=[d]*13, index=[d]*13,
                missing=missing, required=required)


class Pairs(unittest.TestCase):
    def test_indices(self):
        self.assertEqual(candidates(45, 0), (2, 14))
        self.assertEqual(candidates(135, 1), (7, 11))
        self.assertEqual(candidates(90, 0), (4, 12))

    def test_no_signal(self):
        result = select([item(14), item(2)])
        self.assertTrue(result['tie'])
        self.assertEqual(result['choices']['dense'], 0)
        self.assertEqual(result['choices']['tie_negative'], 1)
        self.assertEqual(result['gap_only']['dense'], None)

    def test_priorities(self):
        a, b = item(14, .1, 1, 10), item(2, .1, 2, 10)
        self.assertEqual(select([a, b])['choices']['dense'], 1)
        a['dense'][0] = -.001
        prior = select([a, b])
        self.assertEqual(prior['choices']['dense'], 0)
        self.assertEqual(prior['choices']['current'], 1)
        self.assertEqual(prior['point_veto'], [False, False])
        a['dense'][0] = -.0011
        self.assertTrue(select([a, b])['point_veto'][1])

    def test_asymmetric_missing(self):
        with self.assertRaises(ValueError):
            select([item(14, .05), item(2)])

    def test_sign_count(self):
        rows = [dict(select([item(2), item(14)]), key=f's{i:02d}_w0', truth='PF') for i in range(6)]
        self.assertEqual(group(rows+rows)['k'], 6)
        self.assertEqual(group(rows)['best_possible_sign_p'], .03125)
        self.assertEqual(group(rows[:-1])['best_possible_sign_p'], .0625)
        self.assertEqual(group([])['best_possible_sign_p'], 1.)

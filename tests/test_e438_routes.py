import unittest

from experiments.E4_38_reread.routes import ARMS, cases, derive, plans, signature


class Routes(unittest.TestCase):
    def test_directions_and_counts(self):
        selected = list(cases())
        self.assertEqual(len(set(selected)), 24)
        for seed, world, side in selected:
            self.assertEqual(side, 'left' if seed % 2 else 'right')
            self.assertIn(world, ('O', side[0].upper()))

    def test_transformations_preserve_support_count(self):
        cells = [[1, [1, 51, 52, 1600, 3200]]]
        self.assertEqual(derive('wrong', cells), ('qk', [[1561, [25, 27, 78, 1574, 3174]]]))
        self.assertEqual(derive('recent', cells), ('uniform', [[1561, [3200]]]))
        a = derive('random', cells)
        self.assertEqual(a, derive('random', cells))
        self.assertEqual([j//1560 for j in a[1][0][1]], [0, 0, 0, 1, 2])
        self.assertNotEqual(signature(*a), signature(*derive('indexed', cells)))

    def test_reuse_only_identical_in_same_request(self):
        cells = [[1, [4, 33]]]
        row = dict(cells=dict(indexed=cells, fixed8=cells, fixed48=[]))
        aliases = {op['arm']: op['alias'] for op in plans(row)}
        self.assertEqual(list(aliases), list(ARMS))
        self.assertEqual(aliases['fixed8'], 'indexed')
        self.assertEqual(aliases['fixed48'], 'native')
        self.assertEqual(aliases['recent'], 'uniform')
        self.assertIsNone(aliases['uniform'])

    def test_invalid_keys(self):
        for bad in ([[1, []]], [[1, [4, 4]]], [[1, [-1]]], [[1, [6240]]], [[1560, [1]]],
                    [[0, [1]], [0, [2]]]):
            with self.assertRaises(ValueError):
                derive('uniform', bad)

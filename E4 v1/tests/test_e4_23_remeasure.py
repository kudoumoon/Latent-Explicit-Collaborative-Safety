import unittest

from experiments.E4_23_view.remeasure import choose


class FrozenViewChoice(unittest.TestCase):
    def test_choose(self):
        row = dict(remaining=[2, 1, 0, 0, 0, 1, 3, 2], facing=4)
        self.assertEqual(choose(row), 4)
        self.assertEqual(choose(dict(row, facing=5)), 2)
        self.assertEqual(choose(dict(row, remaining=[0]*8)), 4)

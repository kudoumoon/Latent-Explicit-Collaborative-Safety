import unittest
import numpy as np
from experiments.E4_68F_relations.exchange import match


class Exchange(unittest.TestCase):
    def test_bounds_and_no_reuse(self):
        left, right = match(np.arange(3), np.arange(3, 7), np.array([1, 1, 2, 1, 6, 2, 2]),
                            np.array([0., .1, 1., .05, 0., .7, 1.]),
                            np.array([1, 1, 0, 1, 1, 0, 1]))
        self.assertEqual(len(left), 2)
        self.assertEqual(set(right), {3, 5})

    def test_public_aggregate_serializes_numpy_effects(self):
        import json
        from experiments.E4_68F_relations.exchange import reduce_rows
        common = dict(energy=1., penalty=0., valid=1., tiles=1, overlap=1,
                      original=.2, effect=np.float64(.1), delta_component=None,
                      drop=.1, rise=0., selectivity=None, stable_effect=None,
                      parent=1, h=0, k=1, d=0)
        row = json.loads(json.dumps(reduce_rows([dict(common, name=name)
                                                 for name in ('true', 'shifted')])))
        self.assertEqual(row['true']['positive'], 1)

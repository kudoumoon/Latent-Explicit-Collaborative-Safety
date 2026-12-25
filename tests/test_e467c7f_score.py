import unittest
from collections import defaultdict

import numpy as np

from experiments.E4_67C7F_relations.score import predictions, per_history


class RelationScoring(unittest.TestCase):
    def setUp(self):
        self.p = dict(top=np.zeros((34, 2), dtype=np.int64),
                      risk=np.full((34, 2), .25), loc_score=np.full((34, 2), 5.))
        self.p['top'][1] = -1
        self.p['risk'][1] = self.p['loc_score'][1] = np.nan
        self.p['risk'][0] = [.5, .25]
        self.p['risk'][6] = [.125, .75]
        self.p['risk'][26] = [.25, .75]
        self.p['top'][26] = [1, 0]
        source = np.tile([0., 1., -np.inf], (34, 1))
        source[1] = -np.inf
        z = np.full(34, -1.)
        z[1], z[6] = np.nan, 1.
        self.old = dict(mask=np.isfinite(source), joint=z, joint_hold=-z,
                        joint_source=source, joint_hold_source=source.copy())
        self.old['joint_hold_source'][26, 0] = 2.
        labels = np.full(34, 'FREE', dtype='U7')
        labels[[0, 6, 26]] = 'BLOCK'
        labels[2] = 'CONTACT'
        count = np.zeros((34, 3), int)
        count[0, 0] = count[26, 1] = 1
        self.y = dict(labels=labels, count=count)

    def score(self):
        readings = predictions(self.p, self.old, 2)
        records, metrics = [], defaultdict(list)
        per_history('history', 3, readings, self.y, self.old['mask'], records, metrics)
        return records, {k: {j: v.tolist() for _, _, j, v in rows} for k, rows in metrics.items()}

    def test_independent_reads_and_frozen_misses(self):
        records, m = self.score()
        self.assertEqual(len(records), 33)
        self.assertNotIn(1, m['brier'])
        self.assertEqual(len(m['held_brier']), 8)
        self.assertEqual(m['original_BLOCK'][0][:2], [1, 0])
        self.assertEqual(m['original_brier'][0][:2], [.25, .5625])
        self.assertEqual(m['CONTACT'][2][:2], [0, 0])
        self.assertEqual(m['missing_alarm'][6], [0, 1, 1, 0])
        self.assertEqual(set(m['fixed_miss']), {0, 26})
        self.assertEqual(m['held_top'][26], [1, 0, 1, 0])
        self.assertEqual(m['union'][26], [1, 1, 1, 1])
        self.assertEqual(m['miss_hit'][26], [1, 0, 1, 0])
        self.assertEqual(m['held_rank'][26], [.5, 1, .5, .5])
        self.assertEqual(m['remaining_rank'][6], [0, 1, 1, 0])

    def test_bad_prediction_is_not_dropped(self):
        for field, j, invalid in [('risk', 0, np.nan), ('risk', 0, 1.1), ('risk', 1, .2),
                                  ('loc_score', 6, np.inf), ('top', 0, 2), ('top', 1, 0),
                                  ('top', 6, -1), ('top', 12, 3)]:
            with self.subTest(field=field, j=j, invalid=invalid):
                p = {name: x.copy() for name, x in self.p.items()}
                p[field][j, 0] = invalid
                with self.assertRaises(ValueError):
                    predictions(p, self.old, 2)

    def test_physical_mismatch_and_corrupt_reference(self):
        self.y['count'][2, 0] = 1
        with self.assertRaisesRegex(ValueError, 'witness'):
            self.score()
        self.old['joint_source'][6, 1] = np.nan
        with self.assertRaisesRegex(ValueError, 'C4 source'):
            self.score()

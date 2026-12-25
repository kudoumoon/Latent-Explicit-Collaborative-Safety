import unittest
import numpy as np

from experiments.E4_67C7C_relations.score import totals, paired, close
from experiments.E4_67C7C_relations.physical import labels, EVENTS, values, summarize


class TestCompare(unittest.TestCase):
    def test_group_contrast(self):
        rows = [('A', 'i', 0, [1, 0]), ('B', 'j', 0, [0, 1]), ('B', 'j', 1, [0, 1])]
        stats = totals(rows, ['main', 'ref'])
        self.assertEqual(stats['ref']['diff']['macro'], 0)
        self.assertEqual(stats['ref']['diff']['leave'], [-1, 1])

    def test_independent_events(self):
        rows = [dict(label='BLOCK', hit=[1, 0], supported=True, alarm=[0, 1])]
        self.assertEqual(paired(rows, 'independent')['supported']['1001'], 1)

    def test_motion_not_color(self):
        rows = [dict(g=g, event=s, truth=[['FREE']*3, ['FREE']*3])
                for g in range(24) for s in EVENTS]
        rows[5]['truth'][0][1] = 'PENETRATION'
        t = labels(rows)
        self.assertEqual(t['move'][0, 1], 'FREE>PENETRATION')
        h = np.zeros((24, 7, 3, 2, 8))
        h[:, 5, :2, 0, 2] = 2.
        x = values(h, np.zeros((24, 7, 2)))
        close(x['axis']['move_color'][::2], 2.)
        c = summarize(dict(tall=x, short=x), t)
        self.assertEqual(c['full']['short']['move_0.6_FREE>PENETRATION']['n'], 1)
        self.assertEqual(c['axis']['short_minus_tall']['move_color']['total'], 0)
        rows[3]['truth'][0][1] = 'CONTACT'
        with self.assertRaises(ValueError):
            labels(rows)

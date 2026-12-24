import unittest

from experiments.E4_67C4_safety.witness import select, decide, read_tile
from experiments.E4_67C4_safety.fixtures import world, frame, targets


class Witness(unittest.TestCase):
    def test_equal_budget(self):
        w = world(30, .6, False, True)
        _, _, d = frame(w, 4, 'static')
        loc = targets(d, w.poses[4], w.axes)
        blocks = [read_tile(d, loc[s], w.poses[4], w.axes[s]) for s in range(2)]
        for b in blocks:
            self.assertEqual(b['count'][:2], [0, 0])
            self.assertGreater(b['count'][2], 0)
        queries = [[dict(gap=.2, decision='PASS') for j in range(3)] for s in range(2)]
        queries[0][2].update(gap=-.1, decision='REJECT')
        scores = {k: [1., 1.] for k in ('joint', 'full', 'H', 'HH', 'risk', 'rgb', 'low')}
        picks, _ = select(scores, queries, blocks)
        self.assertEqual(picks['conflict'], (1,))
        self.assertEqual(picks['joint'], (0,))
        self.assertEqual(decide(queries, blocks, (1,))[1], ['PASS', 'PASS', 'REJECT'])
        self.assertEqual(decide(queries, [], ())[1], ['PASS']*3)

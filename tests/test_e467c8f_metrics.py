import json
import unittest

from experiments.E4_67C8F_sources.metrics import panel


def record(i, a, group, good, base, alarm, label='BLOCK'):
    return dict(i=i, a=a, g=group, label=label, alarm=alarm, supported=label == 'BLOCK',
                methods={'joint': good, 'geom': base})


def entry(ids, pick, first, hit, positive):
    return dict(ids=ids, pick=pick, first=first, hit=hit, any=first or hit, tie=False,
                positive=positive)


WIN = entry([1, 2], 2, False, True, True)
LOSS = entry([1, 2], 2, True, False, True)
EMPTY = entry([], -1, False, False, False)
ONE = entry([2], 2, True, True, False)
CLEAR = entry([4], 4, False, False, False)


class Metrics(unittest.TestCase):
    def test_unselected_and_group_weights(self):
        rows = [record('a', 0, 5, WIN, LOSS, True), record('a', 2, 5, WIN, EMPTY, False),
                record('b', 0, 8, EMPTY, ONE, True), record('b', 2, 8, CLEAR, CLEAR, False, 'FREE')]
        d = panel(rows, 2)
        json.dumps(d, allow_nan=False)
        m = d['joint']
        self.assertEqual(m['costs'], dict(sizes=[1, 1, 2], reads=5, unique=3,
                                          selected=3, unique_selected=2))
        self.assertEqual([m['block'][k] for k in ('hit', 'gain', 'loss', 'macro')], [2, 2, 0, .5])
        self.assertEqual([m['block'][k] for k in ('both', 'only_alarm', 'only_hit', 'neither')],
                         [1, 1, 1, 0])
        self.assertEqual([m[k]['n'] for k in ('command', 'silent', 'contact')], [2, 1, 0])
        self.assertEqual([m['all'][k] for k in ('tp', 'fp', 'fn', 'tn', 'unknown')], [2, 0, 0, 1, 1])
        self.assertEqual([d['geom']['all'][k] for k in ('tp', 'fp', 'fn', 'tn', 'unknown')],
                         [0, 1, 1, 1, 1])
        v = m['versus']['geom']
        self.assertEqual([v[k] for k in ('gain', 'loss', 'delta', 'leave')], [2, 1, 0., [-1., 1.]])
        self.assertEqual(v['full']['n'], 1)
        self.assertIsNone(v['full']['leave'])
        self.assertIsNone(m['contact']['macro'])

    def test_duplicate_and_unregistered_picks(self):
        x = record('a', 0, 3, WIN, LOSS, False)
        with self.assertRaises(ValueError):
            panel([x, x], 2)
        with self.assertRaises(ValueError):
            panel([x], 1)
        for invalid in (dict(WIN, ids=[2, 2]), dict(WIN, pick=3), dict(WIN, pick=-1)):
            with self.assertRaises(ValueError):
                panel([record('a', 0, 3, invalid, LOSS, False)], 2)

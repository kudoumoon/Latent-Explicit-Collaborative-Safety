import unittest
import numpy as np

from experiments.E4_67C17_intent import mechanism as m, replay


class SingleRequest(unittest.TestCase):
    def query(self, matched, length=.4):
        weights = []
        for size in ((13, 9) if matched else (7, 6)):
            weights.append((np.zeros(size), np.ones(size), np.r_[-2., np.zeros(size)]))
        axis = np.array([1., 0.])
        j = m.movement(axis, axis*length)
        old = np.zeros((9, j+1), int)
        old[4] = 2
        args = dict(axis=axis, old_count=old, old_gap=np.where(old > 0, -.01, .01),
                    contrast=np.arange(9), matched=matched, ids=m.d.slate(112), base='PASS')
        if matched:
            args.update(reference=old[:, -1], coarse=old)
        return m.Reader('C' if matched else 'D', tuple(weights)), axis*length, args

    def test_all_prefixes(self):
        for matched in (False, True):
            for length in m.fb.LENGTH:
                reader, v, args = self.query(matched, length)
                z = m.ask(reader, v, **args)
                self.assertEqual(z.movement, tuple(v))
                self.assertTrue(z.request and z.conflict and not z.alert)
                self.assertEqual(z.requires_new_observation, not matched)
                self.assertEqual(z.maintenance_request, matched)
                if not matched:
                    self.assertIsNone(z.maintenance_candidate)
                self.assertFalse(hasattr(z, 'decision'))
                self.assertEqual(z.evidence_frame, 8 if matched else 4)

    def test_input_guards(self):
        reader, v, kw = self.query(False)
        for vector in (-v, v*2.5, v*np.nan):
            with self.assertRaises(ValueError):
                m.ask(reader, vector, **kw)
        with self.assertRaises(ValueError):
            m.ask(reader, v, **kw, reference=np.ones(9))

    def test_reordered(self):
        c = np.zeros(9)
        h = c.copy()
        ids = m.d.slate(112)
        self.assertEqual(m.maintain(c, h, ids), 4)
        h[7] = 1
        self.assertEqual(m.maintain(c, h, ids), 7)
        c[2] = 3
        self.assertEqual(m.maintain(c, h, ids), 2)

    def test_cost_strata(self):
        base = np.ones((2, 2, 3), bool)
        take = np.zeros_like(base)
        take[0, 0, 0] = True
        self.assertAlmostEqual(replay.expectation(base, ~base, take, take, np.arange(2)), .5)

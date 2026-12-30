"""Tiny CPU fixtures for M4 advisory overlays. No training or private records."""
import unittest

import numpy as np

from experiments.E4_68M_relations import witness_guard as g


class Guard(unittest.TestCase):
    def test_stable_ray_sphere(self):
        # Intrinsics place the one pixel on the forward axis. Include a stop.
        actions = np.array([[0., 0., 1.], [1., 0., 0.], [0., 0., 0.]])
        xy = (np.zeros(1), np.zeros(1))
        for depths, stable in [([1., 1., 1.], True), ([1., 0., 1.], False),
                               ([1., 1.002, 1.], False), ([1.2]*3, False)]:
            hints = g.i8.supports(np.array(depths)[:, None], xy, np.eye(3), actions)
            self.assertEqual(hints['sphere'].tolist(), [stable, False, False])

    def test_paid_and_legacy_excluded_from_centre(self):
        centre = np.array([1, 1, 0, 0, 0, 0], bool)
        extra = np.array([1, 0, 1, 0, 0, 0], bool)
        g4 = np.array([1, 0, 1, 1, 0, 0], bool)
        measured = np.array([0, 0, 0, 0, 1, 0], bool)
        p = dict(g4=g4, measured=measured, before=g4, static=g4, static_measured=measured)
        c, e = dict(sphere=centre), dict(sphere=extra)
        hints = g.guards(c, e, p, g.i8.policies(c, e, p))
        for key, indices in [('centre', [0, 1]), ('extra_only', [2]), ('g4_centre', [0]),
                             ('g4_union', [0, 2]), ('i8', [0, 4]), ('i8_paid', [0, 2, 4])]:
            self.assertEqual(np.flatnonzero(hints[key]).tolist(), indices)

    def test_shared_floor_and_half_inclusive(self):
        state = np.array([[.5, .3, 0., .2], [.6, .4, 0., 0.], [.5, .2, .3, 0.]])
        risk = np.array([.5, .4, .5])
        hints = dict(centre=np.array([False, True, False]))
        fixed, flags = g.apply(risk, state, hints)
        np.testing.assert_allclose(fixed, [.5, .4, .2])
        for key in ('none', 'fixed', 'fixed_centre'):
            self.assertEqual(flags[key].tolist(), [True, False, True])
        self.assertTrue(flags['centre'].all())
        risk[0] = .5 - 1.e-8
        with self.assertRaisesRegex(ValueError, 'floor'):
            g.apply(risk, state, hints)

    def test_denominators_and_group_overlap(self):
        code = np.array([[1, 2, 3], [0, 0, 1], [1, 0, 0]])
        contact = np.zeros_like(code, bool)
        contact[1, 1] = True
        base = np.zeros_like(contact)
        base[1, 2] = True
        alarm = np.ones_like(base)
        alarm[2] = False
        stats = g.report(code, contact, np.array([0, 0, 1]), base, alarm)
        self.assertEqual(stats['added'], dict.fromkeys(g.CLASSES, 1))
        self.assertEqual((stats['miss'], stats['free'], stats['contact']), (1, 1, 1))
        self.assertEqual((stats['helped_components'], stats['harmed_components']), (1, 1))
        self.assertEqual(stats['original'], dict(fixed_only=1, active_only=0, both=0,
                                                 free=1, contact=0))
        with self.assertRaisesRegex(ValueError, 'withdrawal'):
            g.changes(code, contact, alarm, base)

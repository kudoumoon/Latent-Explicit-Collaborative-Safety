import unittest
from math import pi

import numpy as np

from wms.observed_faces import clip_faces, observe, prepare, sweep_gap
from wms.sweep import state, verify


class ObservedFaceTests(unittest.TestCase):
    def setUp(self):
        self.faces = dict(F=(3, -1.04, .9), R=(4, -.95, 1.02),
                          L=(-1, 3.01, 4.1), H=(1, 2.95, 3.99))

    def test_clip_never_fills_or_mutates(self):
        clipped = clip_faces(self.faces)
        self.assertEqual(clipped, dict(F=(3, -1, .9), R=(4, -.95, 1),
                                       L=(-1, 3.01, 4), H=(1, 3, 3.99)))
        self.assertEqual(self.faces['F'], (3, -1.04, .9))
        with self.assertRaises(ValueError):
            clip_faces(dict(self.faces, H=(1, 5, 6)))

    def test_no_rear_inference(self):
        cmd = ([5, 0, .85], pi, .85, 0, 1)
        front = prepare({'marker': {'F': self.faces['F']}}, 'F')
        self.assertEqual(state(sweep_gap(cmd, .25, front)), verify('sweep', cmd, .25, front[0]))
        self.assertEqual(state(sweep_gap(cmd, .25, front)), 'FREE')
        self.assertAlmostEqual(sweep_gap(cmd, .25, prepare({'marker': self.faces}, 'FR')), -.1)

    def test_side_sweep_both_turns_and_stationary_contact(self):
        # Radius-one semicircles about (3.5, +/-2) reach y=+/-1 at mid-turn.
        for sign in (-1, 1):
            obj = {'F': (10, -3, 3), 'H': (sign, 3, 4)}
            geo = prepare({'marker': obj}, 'FH')
            cmd = ([2.5, 2*sign, .85], -sign*pi/2, pi, sign*pi, 1)
            self.assertAlmostEqual(sweep_gap(cmd, .25, geo), -.25)
            cmd = ([3.5, 1.25*sign, .85], 0, 0, 0, 1)
            self.assertEqual(state(sweep_gap(cmd, .25, geo)), 'CONTACT')

    def test_missing_color_is_exposed(self):
        frame = dict(depth=np.ones((3, 3)), valid=np.ones((3, 3), dtype=bool),
                     rgb=np.zeros((3, 3, 3)), K=np.eye(3), camera_to_world=np.eye(4),
                     eye=np.zeros(3))
        with self.assertRaisesRegex(ValueError, 'Missing'):
            observe(frame, 'wall', 0, 1, 4, .85)


class ReportingTests(unittest.TestCase):
    def test_penetration_only_and_contact_free_split(self):
        from experiments.E1_8_observation_coverage.reporting import score
        labels = [('PENETRATION', 'CONTACT'), ('PENETRATION', 'PENETRATION'),
                  ('CONTACT', 'PENETRATION'), ('FREE', 'CONTACT'), ('CONTACT', 'CONTACT')]
        rows = [dict(case=i, reference=a, F=b) for i, (a, b) in enumerate(labels)]
        stats = score(rows, 'F')
        self.assertEqual([stats[k] for k in ('tp', 'tn', 'fp', 'fn')], [1, 2, 1, 1])
        self.assertEqual(stats['contact_free_disagreements'], [3])
        self.assertEqual(stats['contact_hits'], 1)
        self.assertEqual(stats['correct_three'], 2)


class DiagnosticTests(unittest.TestCase):
    def test_gap_requires_an_explicit_continuity_assumption(self):
        from experiments.E1_8_observation_coverage.diagnose import hypotheses
        views = dict(F=([0, .1], [0, .9]), R=([1, .1], [1, .9]),
                     L=([.1, 0], [.9, 0]), H=([.1, 1], [.9, 1]))
        observed = {'marker': {key: dict(lower=a, upper=b) for key, (a, b) in views.items()}}
        measured, assumed = hypotheses(observed)
        cmd = ([1.15, 1.15, .85], 0, 0, 0, 1)
        self.assertEqual(state(sweep_gap(cmd, .25, measured)), 'FREE')
        self.assertEqual(state(sweep_gap(cmd, .25, assumed)), 'PENETRATION')
        del observed['marker']['H']
        with self.assertRaises(KeyError):
            hypotheses(observed)

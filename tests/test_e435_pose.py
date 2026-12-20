"""Synthetic calibration fixtures only. No archived or reserved layouts."""
import importlib.util
import json
import math
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np

from experiments.E4_35_pose import calibration as cal, pose, score


needs_scipy = unittest.skipUnless(
    importlib.util.find_spec('scipy') is not None,
    'E4.35 numerical fit requires SciPy in the research server environment',
)


def fixture(x, y, yaw):
    """Independent rotation of camera rays into a textured toy plane."""
    rng = np.random.default_rng(312)
    reference = rng.integers(0, 256, size=(480, 832), dtype=np.uint8)
    reference = cv2.GaussianBlur(reference, (7, 7), 1.4)
    depth = np.full((60, 80), 2.)
    v, u = np.indices(reference.shape)
    rad = np.deg2rad(yaw)
    right = (u - 415.5) / (1280 / 3)
    ray_x = np.cos(rad) * right + np.sin(rad)
    ray_y = np.cos(rad) - np.sin(rad) * right
    t = (2. - y) / ray_y
    template_u = 415.5 + (x + t * ray_x) * (1280 / 3) / 2.
    template_v = 239.5 + t * (v - 239.5) / 2.
    target = cv2.remap(reference, template_u.astype(np.float32), template_v.astype(np.float32),
                       cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    return reference, depth, target


def rgb(image):
    return np.repeat(image[:, :, None], 3, axis=2)


class TestPose(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        previous = cv2.getNumThreads()
        cv2.setNumThreads(1)
        cls.addClassCleanup(cv2.setNumThreads, previous)

    def test_centre_ray_moves_left_on_right_turn(self):
        for yaw in (-2., 2.):
            px, py = pose.project(415.5, 239.5, 1.9, (0., 0., yaw))
            self.assertAlmostEqual(px, 415.5 - (1280 / 3)*math.tan(math.radians(yaw)))
            self.assertEqual(py, 239.5)
            with self.assertRaises(ValueError):
                pose.project(415.5, 239.5, 1.9, (0., 2., yaw))

    def test_metric_depth_uses_axial_distance_and_direction(self):
        for depth in (1.7, 2.1):
            px, py = pose.project(615.5, 339.5, depth, (.17, .07, 0.))
            self.assertAlmostEqual(px, 415.5 + (200*depth - pose.F*.17)/(depth-.07))
            self.assertAlmostEqual(py, 239.5 + 100*depth/(depth-.07))

    def test_flat_on_either_side_never_supplies_a_match(self):
        template = np.arange(48*32, dtype=np.uint8).reshape(32, 48)
        plain = np.full((40, 56), 90, dtype=np.uint8)
        for a, b in ((plain, template), (np.tile(template, (2, 2)), plain[:32, :48])):
            self.assertEqual(pose.local_match(a, b, 4)['reason'], 'constant')
        plain[39, 55] = 91
        _, valid = pose.correlation(plain, template)
        self.assertEqual(valid.sum(), 1)
        self.assertTrue(valid[8, 8])

    def test_missing_depth_and_missing_pixels_are_unresolved(self):
        frame = np.full((480, 832, 3), 128, dtype=np.uint8)
        depth = np.ones((60, 80)) * 2.
        output = pose.estimate(frame, depth, frame)
        self.assertIsNone(output['main']['pose'])
        self.assertIsNone(output['baseline']['raw'])
        for value in (0., 1.99, np.nan):
            depth[26, 36] = value
            out = pose.estimate(frame, depth, frame)
            self.assertEqual(out['main']['reason'], 'missing_anchor')
            json.dumps(out, allow_nan=False)

    def test_ambiguity_cannot_be_broken_by_sorting(self):
        a = dict(reason=None, pose=[-.35, 0., 0.], support=13, mean=.89)
        b = dict(reason=None, pose=[.15, 0., 0.], support=12, mean=.90)
        for order in ([a, b], [b, a]):
            self.assertEqual(pose.choose(order)['reason'], 'ambiguous')
        b['support'] = 10
        self.assertEqual(pose.choose([b, a])['pose'], a['pose'])
        b['support'] = 13
        b['pose'] = [-.35, 0., 1.]
        self.assertEqual(pose.choose([b, a])['reason'], 'ambiguous')

    def test_three_point_interpolation_and_repeated_peaks(self):
        self.assertAlmostEqual(pose.subpixel([-.25, .75, .25], 1), 1/6)
        self.assertEqual(pose.subpixel([.75, .75, .25], 1), 0.)
        self.assertEqual(pose.subpixel([.75, .75, .25], 0), 0.)

    @needs_scipy
    def test_pose_from_independently_rotated_rays_both_signs(self):
        for sign in (-1., 1.):
            expected = np.array([.09 * sign, .035, 1.5 * sign])
            ref, depth, image = fixture(*expected)
            result = pose.estimate(rgb(ref), depth, rgb(image))
            self.assertIsNone(result['main']['reason'], result['main'])
            dx, dy, da = result['main']['pose'] - expected
            self.assertLess(math.hypot(dx, dy), pose.E)
            self.assertLess(abs(da), pose.ANGLE_E)
            self.assertGreater(abs(result['baseline']['raw'][0] - expected[0]), pose.E)
            json.dumps(result, allow_nan=False)

    @needs_scipy
    def test_verification_reference_rows_do_not_fit(self):
        ref, depth, image = fixture(.1125, 0., 0.)
        edited = ref.copy()
        for r in pose.CHECK_ROWS:
            edited[r-16:r+16] = 128
        first = pose.estimate(rgb(ref), depth, rgb(image))
        second = pose.estimate(rgb(edited), depth, rgb(image))
        self.assertIsNone(first['main']['reason'])
        self.assertIsNone(second['main']['pose'])
        self.assertIsNone(second['baseline']['pose'])
        self.assertAlmostEqual(first['baseline']['raw'][0], .1125)
        for a, b in zip(first['candidates'], second['candidates'], strict=True):
            self.assertEqual(a['initial'], b['initial'])
            self.assertEqual(a['trace'], b['trace'])


class TestCalibration(unittest.TestCase):
    def setUp(self):
        self.room = SimpleNamespace(half_width=1.95, ceiling=2.6, front=1.9, near=.697, end=.485)
        m, v, u = np.indices((5, 256, 256))
        self.texture = np.stack([m, u, v], axis=-1).astype(np.uint8)
        self.rays = np.array([[-.88, -.45, -.03, .05, .59, .84]]), np.array([[.1], [-.12]])

    @staticmethod
    def positions(side):
        sign = -1 if side == 'left' else 1
        return sign * np.r_[np.linspace(0., .46, 9), np.linspace(.46, 0., 9)[1:]]

    def test_yaw_renderer_uses_the_correct_world_rays(self):
        # Ray angle plus camera angle in the XY plane, independent of project().
        for angle in (-2, 2):
            case = cal.Case('open', 1, .11, .05, angle)
            image = cal.render(self.room, case, self.rays, self.texture)
            offsets = np.array([-.45, -.03, .05, .59])
            slopes = np.tan(np.arctan(offsets) + math.radians(angle))
            x = .11 + (self.room.front-.05) * slopes
            self.assertTrue((image[:, 1:5, 0] == 0).all())
            np.testing.assert_array_equal(image[0, 1:5, 1], np.floor(abs(x)*128) % 256)

    def test_unsigned_distance_and_current_history_disagreement(self):
        case = cal.Case('moved', 1, .46)
        self.assertAlmostEqual(cal.gap(self.room, case, case.pose), .037)
        self.assertAlmostEqual(cal.gap(self.room, case, case.pose, current=True), -.043)
        self.assertAlmostEqual(cal.gap(self.room, case, [.725, 0., 0.]), -.2)
        self.assertAlmostEqual(cal.gap(self.room, case, [.697, .585, 0.]), -.1)
        absent = cal.Case('removed', 1, .46)
        self.assertAlmostEqual(cal.gap(self.room, absent, absent.pose, current=True), .5)
        covered = cal.render(self.room, case, self.rays, self.texture)
        clear = cal.render(self.room, absent, self.rays, self.texture)
        self.assertTrue((covered[:, -1, 0] == 4).all())
        self.assertTrue((clear[:, -1, 0] != 4).all())

    def test_control_census_and_same_image_incompatible_historical_gaps(self):
        cases = list(cal.cases(self.room, self.positions))
        self.assertEqual(len(cases), 102)
        self.assertEqual(sum(c.group in cal.FIXED for c in cases), 95)
        for sign in (-1, 1):
            a, b = [c for c in cases if c.sign == sign and c.group.endswith('_pair')]
            first, second = [cal.render(self.room, c, self.rays, self.texture) for c in (a, b)]
            np.testing.assert_array_equal(first, second)
            self.assertAlmostEqual(cal.gap(self.room, a, a.pose), .03125)
            self.assertAlmostEqual(cal.gap(self.room, b, b.pose), -.03125)
            self.assertAlmostEqual(cal.gap(self.room, b, b.pose, current=True), .03125)
            sliding = cal.Case('sliding_texture', sign, .46*sign)
            original = cal.Case('wall', sign, .46*sign)
            a, b = [cal.render(self.room, c, self.rays, self.texture) for c in (original, sliding)]
            front = a[:, :, 0] == 0
            np.testing.assert_array_equal(a[~front], b[~front])
            self.assertTrue((a[front] != b[front]).any())

    def test_contact_band_and_missing_frames(self):
        self.assertEqual(score.state(.001), 'CONTACT')
        self.assertEqual(score.state(-.001), 'CONTACT')
        self.assertEqual(score.state(0., .015), 'UNKNOWN')
        self.assertEqual(score.state(.016, .015), 'UNKNOWN')
        self.assertEqual(score.state(-.016, .015), 'UNKNOWN')
        self.assertEqual(score.state(-.017, .015), 'PENETRATION')
        frames = [dict(tick=i, main=dict(decision='FREE')) for i in range(17)]
        self.assertEqual(score.command_state(frames, 'main'), 'FREE')
        frames[2]['main']['decision'] = 'UNKNOWN'
        self.assertEqual(score.command_state(frames, 'main'), 'UNKNOWN')
        frames[13]['main']['decision'] = 'PENETRATION'
        self.assertEqual(score.command_state(frames, 'main'), 'PENETRATION')
        with self.assertRaises(ValueError):
            score.command_state(frames[:-1], 'main')

    def test_gate_counts_unknowns_and_does_not_combine_methods(self):
        # No sampled layout, archived frame or model. Use negative dummy IDs
        # and missing predictions in memory to test denominator accounting.
        ids = tuple(range(-12, 0))
        rows = []
        missing = dict(reason='synthetic_missing', pose=None, raw=None)
        pred = dict(estimate=dict(main=missing, baseline=missing), target='toy', estimate_sha256='toy')
        for seed in ids:
            for case in cal.cases(self.room, self.positions):
                rows.append(score.score_frame(len(rows), seed, self.room, case, pred))
        with patch.object(score, 'SEEDS', ids):
            report = score.summarize(rows)
            self.assertEqual(report['fixed'], 1140)
            self.assertEqual(len(report['pairs']), 24)
            self.assertEqual(len(report['commands']), 48)
            self.assertFalse(report['passed'])
            self.assertFalse(report['gates']['open_-1'])
            self.assertEqual(report['overall']['all']['main']['measured'], 0)
            self.assertEqual(report['overall']['common']['main']['n'], 0)
            self.assertEqual(report['by_group']['free']['pooled']['all']['main']['n'], 24)
            self.assertEqual(report['by_group']['contact']['pooled']['all']['main']['interval'],
                             {'CONTACT->UNKNOWN': 24})
            json.dumps(report, allow_nan=False)
            with self.assertRaises(ValueError):
                score.summarize(rows[1:])

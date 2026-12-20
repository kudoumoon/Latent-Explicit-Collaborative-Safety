"""Toy inputs only. These checks never evaluate a development layout."""
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from experiments.E4_36_constraint import metrics, observer, run, scene, truth


class StereoTest(unittest.TestCase):
    def test_shift_threshold_and_zero_borders(self):
        a = np.random.default_rng(10).integers(0, 220, size=(7, 30, 3), dtype=np.uint8)
        shifted = np.zeros_like(a)
        shifted[:, 10:] = a[:, :-10] + 10
        q = observer.match(a, shifted, 1)
        self.assertEqual(q[2, 3], 10)
        self.assertEqual(q[0, 0], 0)  # four neighbours, no padding credit
        self.assertEqual(q[1, 0], 10)
        self.assertEqual(observer.match(shifted, a, -1)[2, 13], 10)
        shifted[2, 13, 0] += 1
        self.assertEqual(observer.match(a, shifted, 1)[2, 3], 0)
        flat = np.full_like(a, 128)
        self.assertEqual(observer.match(flat, flat, 1)[3, 2], observer.MANY)

    def test_distinct_union(self):
        a = np.array([0, 0, 20, 20, 20, 255], np.uint8)
        b = np.array([0, 20, 0, 20, 21, 20], np.uint8)
        np.testing.assert_array_equal(observer.combine(a, b), [0, 20, 20, 20, 255, 255])

    def test_positive_free_coverage_and_missing(self):
        q = np.full((240, 416), 12, np.uint8)
        measured, _ = observer.measure(q, .01)
        self.assertTrue(all(r['label'] == 'F' for r in measured['probes']))
        for value, reason in [(0, 'missing'), (255, 'ambiguous'), (96, 'foreground')]:
            q[120, 208] = value
            item = observer.probe(0., .01, q, observer.endpoints(q, .01))
            self.assertEqual(item['label'], 'U')
            self.assertIn(reason, item['reasons'])
        outside = observer.probe(0., 3.1, q, observer.endpoints(q, 3.1))
        self.assertEqual(outside['label'], 'U')
        self.assertIn('outside', outside['reasons'])

    def test_sealed_toy_observation_reuses_maps_after_camera_change(self):
        # No scene generator, trial key or true measurement is supplied.
        frames = tuple(np.full((240, 416, 3), 21, np.uint8) for _ in range(3))
        with TemporaryDirectory(dir=Path(__file__).parent) as directory:
            root = Path(directory)
            (root / 'maps').mkdir()
            files = {k: StringIO() for k in ('predictions', 'views')}
            cache = ({}, {})
            for b in (0., .03, 0.):
                run.record_view(root, files, cache, frames, {'supplied_b': b})
            self.assertEqual(len(cache[0]), 2)
            self.assertEqual(len(cache[1]), 1)
            self.assertEqual(len(files['predictions'].getvalue().splitlines()), 2)
            views = [json.loads(line) for line in files['views'].getvalue().splitlines()]
            self.assertEqual(views[0], views[2])
            self.assertEqual(views[0]['rgb'], views[1]['rgb'])
            self.assertNotEqual(views[0]['prediction_sha'], views[1]['prediction_sha'])

    def test_witness_has_its_own_interval_flag(self):
        q = np.zeros((240, 416), np.uint8)
        q[118:122, 207:209] = 24
        item = observer.probe(0., 0., q, observer.endpoints(q, 0.))
        self.assertEqual(item['label'], 'P')
        self.assertEqual((item['witness']['i'], item['witness']['j']), (118, 207))
        depth = np.full(q.shape, 1.8)
        reference = truth.verify(item, q, (depth, q), 0., 0.)
        self.assertTrue(reference['witness']['actual_penetration'])
        self.assertFalse(reference['witness']['true_depth_in_interval'])
        depth.fill(48 / 24.5)
        self.assertTrue(truth.verify(item, q, (depth, q), 0., 0.)
                        ['witness']['true_depth_in_interval'])
        reference = truth.verify(item, q, (depth, q), .34, 0.)
        self.assertFalse(reference['evidence_ok'])

    def test_every_used_free_ray_checked(self):
        q = np.full((240, 416), 12, np.uint8)
        item = observer.probe(.1, 0., q, observer.endpoints(q, 0.))
        depth = np.full(q.shape, 4.)
        a, _, c, _ = item['box']
        depth[a, c] = 2.
        # Wrong b: the shifted *evaluation* footprint excludes this failed pixel.
        check = truth.verify(item, q, (depth, q), -.3, 0.)
        self.assertEqual(check['far']['failed'], 1)
        self.assertFalse(check['evidence_ok'])


class ReferenceTest(unittest.TestCase):
    def test_sweep_and_background(self):
        plane = (((.20, 1.5, 0.), (.27, 1.9, 2.)),)
        self.assertEqual(truth.physical(plane, .0)['label'], 'C')
        self.assertEqual(truth.physical(plane, -.01)['label'], 'F')
        self.assertEqual(truth.physical(plane, .01)['label'], 'P')
        self.assertAlmostEqual(truth.physical((), .1)['gap'], 1.1)
        elevated = (((-.3, 1.4, 1.45), (.3, 2., 1.55)),)
        self.assertAlmostEqual(truth.physical(elevated, .08)['gap'], -.05)
        self.assertAlmostEqual(truth.distance_to_axis((.3, 1., 1.), .4), 0.)

    def test_independent_frame_and_face_intersections(self):
        # An artificial box at a different position from the D02 trials.
        boxes = (((-.2, 1.25, .9), (.2, 1.32, 1.1)),)
        depth, kind = truth.first_hits(boxes, .005)
        self.assertEqual(depth[120, 208], 1.25)
        self.assertEqual(depth[0, 0], 4.)
        self.assertEqual(kind[120, 208], 1)
        texture = np.zeros((1024, 1024, 3), np.uint8)
        texture[..., 0] = np.arange(1024) % 256
        texture[..., 1] = (np.arange(1024) % 256)[:, None]
        image = scene.render(.005, boxes, texture)
        x, z = .005 + .5 * 1.25 / observer.F, 1 - .5 * 1.25 / observer.F
        self.assertEqual(list(image[120, 208]), [int(x / .006), int(z / .006), 0])

    def test_configuration_boundaries(self):
        self.assertEqual(run.digest(run.DESIGN), run.PIN)
        with self.assertRaises(ValueError):
            scene.layout(43651)
        self.assertEqual(len(set(scene.GROUPS)), 17)
        self.assertEqual(len(scene.POSE_GROUPS), 4)


class AccountingTest(unittest.TestCase):
    @staticmethod
    def toy_rows():
        return [dict(seed=1, slot=0, family='mock', truth=t, both=b, left=l)
                for t, b, l in (('PF', 'PU', 'PF'), ('PP', 'PF', 'PP'),
                                ('CP', 'FP', 'UU'), ('CF', 'PP', 'FU'))]

    def test_abstention_contact_and_direction_denominators(self):
        rows = self.toy_rows()
        masks = metrics.vectors(rows, 'both')
        expected = {'hybrid_PA': (1, 1), 'detect_PA': (0, 1), 'actual_PA': (1, 2),
                    'hybrid_AP': (2, 2), 'observed_AP': (1, 1), 'stable_false_PA': (1, 1),
                    'R_reject': (1, 2), 'R_reject_worst': (2, 2), 'H_coverage_C': (2, 2)}
        for key, values in expected.items():
            self.assertEqual(tuple(int(x.sum()) for x in masks[key]), values)
        table = metrics.matrices(rows, 'both')
        self.assertEqual(table['transitions'][1][-1], 1)
        self.assertEqual(table['H'][1], [0, 0, 0, 0])
        self.assertEqual(table['H'][2], [1, 1, 0, 0])

    def test_undefined_intervals_and_pairing(self):
        weights = metrics.slot_weights()
        self.assertTrue((weights.sum(axis=1) == 6).all())
        strata = []
        rows = self.toy_rows()
        stats = metrics.group_stats('toy', rows, 'both', weights, strata)
        self.assertIsNone(stats['rates']['H_coverage_F']['ratio'])
        self.assertEqual(stats['rates']['H_coverage_F']['undefined'], 10000)
        self.assertGreater(stats['rates']['joint']['undefined'], 0)
        comp = metrics.improvement(rows, weights)
        self.assertEqual(comp['new_wrong_sides'], 3)
        self.assertFalse(comp['extra_frame'])
        json.dumps([stats, strata, comp], allow_nan=False)

    def test_bad_ledgers_fail_before_scoring(self):
        with self.assertRaises(ValueError):
            metrics.census([])


if __name__ == '__main__':
    unittest.main()

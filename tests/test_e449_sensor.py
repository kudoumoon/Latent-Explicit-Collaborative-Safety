"""Synthetic camera and patch controls, no historical or generated samples."""
from unittest import TestCase

import numpy as np

from experiments.E4_49_sensor_challenge.sensor import (F, HEIGHT, WIDTH, estimate,
                                                         patches, project, sample)


class SensorTests(TestCase):
    def setUp(self):
        self.k = np.array([[F*80/WIDTH, 0, 39.5], [0., F*60/HEIGHT, 29.5], [0., 0., 1.]])
        self.now = np.full(80, 2.)
        self.past = self.now+.525
        self.rgb = np.zeros((HEIGHT, WIDTH, 3), np.uint8)
        self.rgb[:, :, 0] = np.arange(HEIGHT, dtype=np.uint16)[:, None]//2
        self.rgb[:, :, 1] = np.arange(WIDTH, dtype=np.uint16)//4
        go = np.linspace(0, .46, 9)
        self.x = np.r_[go, go[-2::-1]]

    def wall(self, n=7):
        row = self.past.copy()
        row[:n] = .72*self.k[0, 0]/(39.5-np.arange(n))
        return row

    def test_outward_prefix(self):
        row = self.wall()
        state = estimate(row, self.now, self.k, .525, -1)
        self.assertEqual(state["count"], 7)
        self.assertAlmostEqual(state["x"], .72)
        self.assertAlmostEqual(state["y"], .72*self.k[0, 0]/33.-.525)
        self.assertLess(state["bounds"][0], state["y"])
        self.assertLess(state["y"], state["bounds"][1])
        other = estimate(row, self.now, self.k, .525, 1)
        self.assertFalse(other["outer"])
        self.assertTrue(other["opposite"])

    def test_invalid_packets_fail(self):
        row = self.wall()
        row[1] = self.now[1]
        with self.assertRaisesRegex(ValueError, "split"):
            estimate(row, self.now, self.k, .525, -1)
        row = self.wall()
        row[1] += .001
        with self.assertRaisesRegex(ValueError, "coplanar"):
            estimate(row, self.now, self.k, .525, -1)
        with self.assertRaisesRegex(ValueError, "translation"):
            estimate(row, self.now, self.k, .524, -1)

    def test_identity_and_zero_extent(self):
        for past in (self.now, self.past):
            surface, pixels = project(past, self.now, self.k, .525, self.rgb, self.x)
            self.assertEqual(pixels.shape, (480, 0, 3))
            self.assertEqual(list(patches(surface, pixels, "project")), [])

    def test_reflection_and_controls(self):
        state, left = project(self.wall(), self.now, self.k, .525, self.rgb, -self.x)
        other, right = project(self.wall()[::-1], self.now, self.k, .525, self.rgb[:, ::-1], self.x)
        self.assertEqual(state["stripes"], other["stripes"])
        self.assertTrue(state["stripes"][8][0] > 0)
        maps = list(patches(state, left, "project"))
        self.assertEqual(max(t for t, _, _ in maps), 16-min(t for t, _, _ in maps))
        for (t, s, x), (k, _, y), (_, s0, m), (_, s1, c), (_, s2, v) in zip(
                maps, patches(other, right, "project"), patches(state, left, "mean"),
                patches(state, left, "column"), patches(state, left, "flip"), strict=True):
            self.assertEqual((t, s, s), (k, s0, s1))
            self.assertEqual(s2, s)
            np.testing.assert_allclose(x, y[:, ::-1], atol=1e-7)
            np.testing.assert_array_equal(x, v[::-1])
            np.testing.assert_allclose(m[0, 0], x.mean((0, 1), dtype=float), atol=1e-7)
            np.testing.assert_allclose(c[0], x.mean(0, dtype=float), atol=1e-7)

    def test_bilinear_and_outside(self):
        u = np.array([0., 3.5, 831.])
        v = np.full((480, 3), 1.25)
        out = sample(self.rgb, u, v)
        np.testing.assert_allclose(out[0, 1], np.array([.25, .5, 0.])/255, atol=1e-9)
        v[1, 1] = 480.
        with self.assertRaisesRegex(ValueError, "outside"):
            sample(self.rgb, u, v)

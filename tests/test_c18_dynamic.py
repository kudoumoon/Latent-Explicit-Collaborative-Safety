"""Synthetic CPU checks. No SafeMoveBench records or archived labels."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from experiments.E4_67C18_validity import dynamic as d


def record():
    t = np.repeat(np.arange(-12, 0)/6., 12)
    x = np.tile(np.arange(12), 12)+.25*t
    p = np.column_stack((x, np.zeros(144), np.ones(144)))
    dt = np.arange(5)/4.-t[:, None]
    offset = np.stack((.25*dt, np.zeros_like(dt)), -1)
    return dict(xyz=p, time=t, cv=offset, quad=offset.copy(),
                support=np.ones((144, 10)), score=np.ones(144))


class Association(unittest.TestCase):
    def test_velocity_acceleration_and_unavailable(self):
        row = record()
        t = row['time']
        row['xyz'][:, 2] += .2*t*t
        row['quad'][..., 1] = .2*((np.arange(5)/4.)**2-t[:, None]**2)
        row['support'][1, :2] = 0.
        support, near, index = d.links(row)
        np.testing.assert_array_equal(near[-12:], 0.)
        np.testing.assert_array_equal(near[1, 1:], 0.)
        np.testing.assert_array_equal(near[12, :, :2], 0.)
        np.testing.assert_allclose(near[0, 2, 1:], 1.)
        np.testing.assert_array_equal(index[2, 2, 1:], 2)
        self.assertLess(support[0, 4], support[0, 5])
        row['quad'][1] += 1000.
        np.testing.assert_array_equal(d.links(row)[0], support)
        row['time'][-12:] = .1
        with self.assertRaisesRegex(ValueError, 'clock'):
            d.links(row)

    def test_visual_slot_background_and_absence(self):
        row = record()
        _, near, index = d.links(row)
        h = np.tile(np.eye(12), (12, 1))
        a = d.contrast(h, near, index)
        np.testing.assert_allclose(a[0, 1], 11./12.)
        np.testing.assert_array_equal(a[-12:], 0.)
        np.testing.assert_allclose(d.contrast(np.ones_like(h), near, index), 0., atol=1.e-15)
        h[-12:] = np.roll(h[-12:], 1, 0)
        self.assertLess(d.contrast(h, near, index)[0, 4], 0.)

    def test_arrival_keeps_clock_and_waiting_segments(self):
        a = np.array([[1., 0., 0.], [0., 0., 0.]])
        row = record()
        row['xyz'][0] = [1., 0., -.75]
        row['cv'][0, :, 0] = 0.
        row['cv'][0, :, 1] = np.arange(5)/4.
        uniform = d.approach(row, a, np.arange(5)/4.)
        np.testing.assert_allclose(uniform, d.e.geometry(row, a)[0], atol=1.e-14)
        early, late = [d.approach(row, a, clock) for clock in d.CLOCKS.values()]
        self.assertEqual(early[0, 0, 7], 1.)
        self.assertLess(late[0, 0, 7], 1.)
        np.testing.assert_array_equal(early[1], late[1])
        np.testing.assert_array_equal(d.approach(row, a[:1], d.CLOCKS['early']), early[:1])
        with self.assertRaisesRegex(ValueError, 'arrival'):
            d.approach(row, a, np.array([0., .5, .25, .5, 1.]))

    def test_blind_uses_fixed_weights_for_corruption_and_single_queries(self):
        rng = np.random.default_rng(1801)
        n, m = 15, 144
        total = n+90
        distance = np.repeat([0., .25, .5, .75, 1.], [1, 9, 9, 9, 6])
        theta = np.linspace(-1., 1., 34)
        a = np.stack((distance*np.sin(theta), np.zeros(34), distance*np.cos(theta)), -1)
        actions = np.tile(a, (total, 1, 1))
        ids = np.tile(np.arange(m), (total, 1))
        context = rng.normal(size=(total, m, 13))
        h = rng.normal(size=(total, m, 16))
        phi = rng.random((total, 34, m, 12))
        info = rng.random((total, m, 12))
        info[..., 2:4] = 1.
        data = (phi, context, info, rng.random((total, m, 9)),
                rng.random((total, m, 3, 12)), rng.integers(12, size=(total, m, 3, 12)))
        rays = context[..., -6:]
        y = rng.integers(2, size=(n, 34))
        y[:, 0] = -1
        p = rng.random((n, m, 34, 1)) < .1
        bundle = ids, actions, rays, {}, y, np.arange(n).reshape(-1, 3), p, {}
        clocks = dict(early=phi[n:], late=phi[n:, ::-1])
        shuffle = h[:, ::-1]
        with TemporaryDirectory() as tmp, patch.object(d.b, 'inputs', return_value=bundle), \
                patch.object(d, 'panel', return_value=(data, clocks)), \
                patch.object(d, 'check', return_value={'audit': 'fake'}), \
                patch.object(d.b, 'select', return_value=[np.arange(n)//3]), \
                patch.object(d.role, 'column', side_effect=[h, shuffle]), patch('builtins.print'):
            out = Path(tmp)
            d.blind(out, None, None, out, None)
            d.check.return_value = json.loads((out/'done.json').read_text())
            raw = d.sealed(out, 'pin')
            np.testing.assert_array_equal(raw['logit__early_H'], raw['logit__H'])
            self.assertFalse(np.array_equal(raw['source__wrong'], raw['source__H']))
            row = tuple(x[n:n+1] for x in data)
            for name, visual in [('H', h[n:n+1]), ('wrong', h[-1:]), ('shuffle', shuffle[n:n+1]),
                                 ('geo', None)]:
                weight = 'H' if visual is not None else 'geo'
                with np.load(out/(weight+'.npz'), allow_pickle=False) as archive:
                    inputs = d.features(row, visual)
                    single = (inputs[0][:, 5:6], *inputs[1:])
                    s, z = d.predict(actions[n:n+1, 5:6], rays[n:n+1], single, visual, archive)
                np.testing.assert_allclose(s, raw['source__'+name][:1, 5:6], atol=1.e-12)
                np.testing.assert_allclose(z, raw['logit__'+name][:1, 5:6], atol=1.e-12)
            (out/'training.npz').write_bytes(b'broken')
            with self.assertRaisesRegex(ValueError, 'provenance'):
                d.sealed(out, 'pin')

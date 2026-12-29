"""Synthetic depth, motion and file boundaries only."""
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from experiments.E4_67C16_value import motion as m


CENTRE = 15*52+26
ACTIONS = np.array([[-.4, 0., 2.], [.8, 0., 2.], [0., 0., 0.]])


def geometry():
    return dict(K_rgb=np.array([[240., 0., 318.], [0., 240., 186.], [0., 0., 1.]]),
                camera_cv=np.tile(np.eye(4), (49, 1, 1)), t_s=np.arange(49)/24.,
                depth_m=np.zeros((49, 360, 624), np.float32))


def moving():
    g = geometry()
    g['camera_cv'][:, 0, 3] = .2*(g['t_s']-2.)
    for t in m.TICKS:
        g['depth_m'][t, 183:190, 315+t:322+t] = 2.
    return g


class MotionTest(unittest.TestCase):
    def test_camera_motion_and_two_opposite_conflicts(self):
        g = moving()
        f = m.estimate(g, [CENTRE])
        p, r = m.retrieve(f, ACTIONS)
        np.testing.assert_allclose(p['velocity'], [[.4, 0.]])
        np.testing.assert_allclose(p['static_xyz'], [[-.4, 0., 2.]])
        np.testing.assert_allclose(p['cv_xyz'], [[.4, 0., 2.]])
        self.assertEqual((p['count'][0], p['span'][0], p['fit'][0]), (12, 2., 1.))
        np.testing.assert_array_equal(r['conflict'][:, 0], [True, True, False])
        np.testing.assert_array_equal(r['direction'][:, 0], [-1., 1., 0.])
        self.assertAlmostEqual(r['static'][0, 0], .20)
        self.assertAlmostEqual(r['cv'][1, 0], .20)
        self.assertAlmostEqual(r['dynamic'][1, 0], 1.)
        self.assertAlmostEqual(r['dynamic_tau'][1, 0], 1.)
        self.assertTrue(r['cv'][0, 0] < 0. < r['static'][0, 0])

    def test_neighbours_and_occlusion(self):
        g = moving()
        # Unobserved neighbours and a depth discontinuity cannot help the centre.
        g['depth_m'][0, 183:190, 315:322] = 0.
        g['depth_m'][0, 186, 318] = 2.
        g['depth_m'][0, 186, 321] = 4.
        p, _ = m.retrieve(m.estimate(g, [CENTRE]), ACTIONS)
        self.assertEqual(p['fit'][0], .5)
        g['depth_m'][48] = 1.
        occluded, _ = m.retrieve(m.estimate(g, [CENTRE]), ACTIONS)
        self.assertEqual(occluded['count'][0], 11)
        self.assertLess(occluded['fit'][0], .5)
        self.assertGreater(occluded['fit'][0], .5*11./12.)

    def test_flat_plane_static_tie_does_not_identify_velocity(self):
        g = geometry()
        g['depth_m'][:] = 2.
        p, r = m.retrieve(m.estimate(g, [CENTRE]), np.array([[0., 0., 2.]]))
        self.assertTrue(p['tie'][0] and p['cv_ok'][0])
        self.assertGreater(p['n_ok'][0], 1)
        np.testing.assert_array_equal(p['velocity'], 0.)
        self.assertEqual(r['direction'][0, 0], 0.)
        self.assertEqual(r['best_hit'][0, 0], r['best_miss'][0, 0])

    def test_no_measurement_or_too_short_is_unknown(self):
        g = geometry()
        g['depth_m'][[0, 4, 8], 186, 318] = 2.
        p, r = m.retrieve(m.estimate(g, [CENTRE, CENTRE+1]), ACTIONS)
        np.testing.assert_array_equal(p['valid'], [True, False])
        self.assertFalse(p['cv_ok'].any())
        self.assertTrue(np.isfinite(r['static'][:, 0]).all())
        self.assertTrue(np.isneginf(r['static'][:, 1]).all())
        for k in ('cv', 'dynamic'):
            self.assertTrue(np.isneginf(r[k]).all())
        self.assertFalse(r['conflict'].any())
        self.assertTrue((r['dynamic_ix'] == -1).all())
        g['depth_m'][12, 186, 318] = 2.
        p, _ = m.retrieve(m.estimate(g, [CENTRE]), ACTIONS)
        self.assertTrue(p['cv_ok'][0])
        self.assertEqual(p['span'][0], .5)

    def test_interior_sweep_cap_and_equal_velocity(self):
        v = np.array([[0., 0.], [0., 2.], [0., 0.]])
        gap, tau = m.sweep(np.array([[0., 0., .2]]), np.array([[.4]]), np.ones((1, 3)),
                           v, np.array([0., 0., 2.]))
        np.testing.assert_allclose(tau, [[.5, 0., .5]])
        np.testing.assert_allclose(gap, [[.1, np.hypot(1., .1), np.hypot(.2, .1)]])
        g = geometry()
        g['depth_m'][:, 186, 318] = 2.
        _, r = m.retrieve(m.estimate(g, [CENTRE]), np.array([[0., 0., 1.8]]))
        self.assertAlmostEqual(r['cv'][0, 0], 0.)
        self.assertFalse(r['conflict'][0, 0])
        self.assertEqual(r['best_hit'][0, 0], 0.)

    def test_tied_directions_and_action_specific_winner(self):
        f = m.estimate(moving(), [CENTRE])
        # Two incompatible motions with equal fit. A smaller velocity wins
        # the fixed tie rule. Its point misses action 1, yet the other hits it.
        j = m.VELOCITIES.index((-1, 0))
        f['score'][0, j] = 1.
        f['ok'][0, j] = True
        f['count'][0, j] = 12
        f['span'][0, j] = 2.
        p, r = m.retrieve(f, ACTIONS)
        self.assertTrue(p['tie'][0])
        self.assertLess(r['cv'][1, 0], 0.)
        self.assertEqual(r['dynamic'][1, 0], 1.)
        self.assertTrue(r['conflict'][0, 0])
        self.assertLess(r['direction'][0, 0], 0.)
        # A centre on the route of the second velocity gives an ambiguous conflict.
        _, other = m.retrieve(f, np.array([[-1., 0., 2.]]))
        self.assertTrue(other['conflict'][0, 0])
        self.assertEqual(other['direction'][0, 0], 0.)

    def test_permutation_and_isolated_estimation(self):
        g = moving()
        idx = [CENTRE, CENTRE+1, CENTRE+4*1560]
        f = m.estimate(g, idx)
        p, r = m.retrieve(f, ACTIONS)
        g['depth_m'][1::4] = 3.
        rev = m.estimate(g, idx[::-1])
        pp, rr = m.retrieve(rev, ACTIONS[::-1])
        for k in m.ADDRESS:
            np.testing.assert_array_equal(pp[k], p[k][::-1])
        for k in m.ACTION:
            np.testing.assert_array_equal(rr[k], r[k][::-1, ::-1])
        for k in ('actions_m', 'role', 'future'):
            with self.assertRaisesRegex(ValueError, 'observation boundary'):
                m.estimate(dict(g, **{k: ACTIONS}), idx)
        g['depth_m'][0, 0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, 'axial depths'):
            m.estimate(g, idx)

    def test_union_reindex_and_pinned_data(self):
        actions = np.c_[np.arange(-17, 17), np.zeros((34, 2))]
        ids = np.array([[CENTRE, CENTRE+1], [CENTRE+1, CENTRE]])
        valid = np.zeros(18720, dtype=bool)
        valid[CENTRE] = True
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'synthetic.npz'
            np.savez_compressed(path, **moving(), actions_m=actions)
            pin = m.digest(path)
            x, raw = m.history((path, pin, ids, actions, valid))
            np.testing.assert_array_equal(raw['ids'], ids[0])
            self.assertEqual(raw['score'].shape, (2, 289))
            for k in m.ACTION:
                self.assertEqual(x[k].shape, (2, 34, 2))
                np.testing.assert_array_equal(x[k][0], x[k][1, :, ::-1])
            with self.assertRaisesRegex(ValueError, 'candidate alignment'):
                m.history((path, pin, ids, actions[::-1], valid))
            with self.assertRaisesRegex(ValueError, 'digest'):
                m.history((path, 'wrong', ids, actions, valid))

    def test_parallel_archive_round_trip(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            (out/'geo').mkdir()
            actions = np.c_[np.arange(-17, 17), np.zeros((34, 2))]
            plans = (np.arange(12)[:, None]*1560+CENTRE+np.arange(12)).ravel()
            ids = np.tile(plans, (len(m.METHODS), 1, 1))
            g = moving()
            _, t, r, c = m._addresses(None)
            valid = (g['depth_m'][t, r, c] > 0)[None, :]
            path = out/'geo/231.npz'
            np.savez_compressed(path, **g, actions_m=actions)
            values = ids, actions[None], valid, {'231': m.digest(path)}
            with patch.object(m, 'DEV', ('231',)), patch.object(m, 'inputs', return_value=values):
                m.main(out, out, out)
                (out/'exit').write_text('0')
                pin = m.digest(out/'done.json')
                x = m.load_seal(out, pin)
                self.assertEqual(x['cv'].shape, (9, 1, 34, 144))
                with np.load(out/'fits.npz', allow_pickle=False) as f:
                    self.assertEqual(f['000_ids'].size, 144)
                    np.testing.assert_array_equal(f['000_ids'], plans)
                    self.assertEqual(f['000_score'].shape, (144, 289))
                (out/'fits.npz').write_bytes(b'changed')
                with self.assertRaisesRegex(ValueError, 'seal'):
                    m.load_seal(out, pin)

    def test_inputs_never_decode_non_observation_fields(self):
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder)
            index, prep = base/'b', base/'p'
            index.mkdir()
            (prep/'geo').mkdir(parents=True)
            for d in (index, prep):
                (d/'exit').write_text('0')
            ids = (np.arange(12)[:, None]*1560+np.arange(12)).ravel()
            plans = {'plan__'+k: np.tile(ids, (90, 1)) for k in m.METHODS}
            np.savez_compressed(index/'private.npz', **plans, valid=np.ones((90, 18720), bool),
                                actions=np.zeros((90, 34, 3)), scenes=np.array([None], object))
            b1 = m.dump(index/'done.json', dict(
                stage='predict', parents=m.memory.PARENTS, methods=list(m.METHODS),
                summary=m.dump(index/'summary.json', {}), script=m.digest(m.memory.__file__),
                private=m.digest(index/'private.npz')))
            g = m.dump(prep/'geo/index.json', dict.fromkeys(m.KEYS, 'fake'))
            p = m.dump(prep/'done.json', dict(histories=321, geo=g))
            with patch.object(m, 'B1', b1), patch.dict(m.PINS, prep1=p):
                slates, _, _, _ = m.inputs(index, prep)
                np.testing.assert_array_equal(slates[0, 0], ids)
                (index/'exit').write_text('1')
                with self.assertRaisesRegex(ValueError, 'receipt'):
                    m.inputs(index, prep)


if __name__ == '__main__':
    unittest.main()

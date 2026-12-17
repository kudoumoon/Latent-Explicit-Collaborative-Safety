import tempfile
from pathlib import Path
import unittest

import numpy as np

from experiments.E4_29_increment import fit, run


class TestIncrement(unittest.TestCase):
    def test_module_line_and_duplicate(self):
        event = dict(stage='query', n=0)
        records = [dict(module='vae'), event]
        self.assertEqual(run.table(records, 'query', 'n'), {(0,): event})
        with self.assertRaises(ValueError):
            run.table(records + [event], 'query', 'n')

    def test_archived_bf16_and_bad_hash(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'x.npy'
            raw = np.array([0x3f80, 0xc000], dtype=np.uint16)
            np.save(path, raw)
            np.testing.assert_equal(fit.bf(path, (2,), run.digest(raw)), [1., -2.])
            with self.assertRaises(ValueError):
                fit.bf(path, (2,), 'stale')

    def test_wall_toggles_and_commanded_pool(self):
        self.assertEqual([run.bits(w, 'left') for w in run.WORLDS], [0, 1, 0, 1])
        d = np.array([[[0, 0], [1, 0], [0, 1], [1, 1]]])
        for _, change, _, value in run.toggles(d):
            self.assertEqual(value[0], 1-change)
        x = np.arange(32.).reshape(2, 2, 4, 2)
        np.testing.assert_allclose(fit.pool(x, 'left'), fit.pool(x[:, :, ::-1], 'right'))

    def test_folds_and_noise_leak(self):
        y = np.arange(64.).reshape(4, 4, 2, 2)
        x = np.ones((64, 2))
        pred = fit.crossfit(x, y, True)
        np.testing.assert_allclose(pred[1], y[[0, 2, 3]].mean())
        x[:, 0] = np.arange(len(x))
        p = fit.crossfit(x, y, False)
        y[1] += 128.
        np.testing.assert_allclose(p[1], fit.crossfit(x, y, False)[1])
        with self.assertRaises(ValueError):
            fit.crossfit(x, y, True)

    def test_ties_and_measured_gain(self):
        loss = np.zeros((12, 4, 2, 2))
        self.assertIsNone(fit.evaluate(loss, loss)['order'])
        self.assertIsNone(run.describe(loss)[0]['common_energy_fraction'])
        loss[..., 1] = 4.
        self.assertEqual(fit.evaluate(loss, loss)['gain'], 2.)
        self.assertEqual(fit.evaluate(loss, -loss)['gain'], -2.)
        self.assertEqual(fit.evaluate(loss, loss*0)['order'], .5)
        report, pairs, contrasts = run.describe(loss)
        self.assertEqual((len(pairs), len(contrasts)), (96, 96))
        self.assertEqual(report['unanimous_layouts'], 12)
        self.assertEqual(report['common_energy_fraction'], 1.)
        self.assertEqual(fit.evaluate(loss, loss*0)['centered_delta_mse'], 0.)

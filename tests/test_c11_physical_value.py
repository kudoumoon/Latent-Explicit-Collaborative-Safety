"""Synthetic checks only; no access to outcomes or experiment directories."""
import unittest
import numpy as np

from experiments.E4_67C11_value.physical_value import (
    fixed, allowed, choose, validate, response, collect, alternatives, Reader, COUNT, CELLS, STATIC)
from experiments.E4_67C11_value.value_supervise import supervise_one, crossfit


class PhysicalValue(unittest.TestCase):
    def test_addresses(self):
        plan = validate(fixed())
        self.assertEqual(len(np.unique(plan)), 144)
        use = allowed()
        self.assertEqual(use.sum(), COUNT-132)
        scores = np.where(use, -2., 100.)
        scores[np.arange(12), plan[:, -1] % CELLS] = -1.
        np.testing.assert_array_equal(choose(scores), plan)
        plan[1, 0] = plan[1, 1]
        with self.assertRaises(ValueError):
            validate(plan)

    def fixture(self):
        rng = np.random.default_rng(37)
        hits = rng.random((34, COUNT, 9)) < .08
        support = hits & (rng.random(hits.shape) < .2)
        return dict(hit=np.packbits(hits, axis=0), supported=np.packbits(support, axis=0),
                    state=rng.integers(0, 5, size=(COUNT, 9))), rng

    def test_exact_swap(self):
        data, rng = self.fixture()
        reader = Reader(rng.normal(size=53)*.03, -1.)
        now = rng.normal(size=(34, 32))
        logits = reader.logit(np.c_[now, collect(data, fixed())])
        for s in range(12):
            p = alternatives(data, reader, logits, s)
            for i in [0, 122, 997, 1559]:
                a = fixed()
                a[s, -1] = s*CELLS+i
                ref = reader.predict(np.c_[now, collect(data, a)])
                np.testing.assert_allclose(p[i], ref, atol=1e-14, rtol=0)
        y = rng.integers(0, 2, size=(3, 34))
        got = supervise_one(data, reader, now, np.tile(logits, (3, 1)), y, np.ones(34))
        np.testing.assert_array_equal(got[:, ~allowed()], 0.)
        np.testing.assert_array_equal(got[:, np.arange(12), fixed()[:, -1] % CELLS], 0.)

    def test_counterfactual_absent_and_changed(self):
        data, _ = self.fixture()
        data['state'][:2] = 4
        data['hit'].fill(0)
        data['hit'][0, 0] = 128
        data['supported'].fill(0)
        z = response(data, np.array([0, 1]))
        np.testing.assert_array_equal(z[0, 0], [1, 0, 1, 0, 1, 0, 1])
        np.testing.assert_array_equal(z[0, 1:], 0.)
        np.testing.assert_array_equal(z[1], 0.)
        data['hit'][0, 19, STATIC] = 255
        np.testing.assert_array_equal(response(data, np.array([0, 1])), z)

    def test_out_of_fold(self):
        rng = np.random.default_rng(41)
        x = rng.normal(size=(20, 34, 7))
        y = rng.integers(0, 2, size=(20, 34))
        fold = np.arange(20) % 5
        p, *_ = crossfit(x, y, fold)
        y[fold == 3] = 1-y[fold == 3]
        q, *_ = crossfit(x, y, fold)
        np.testing.assert_array_equal(p[fold == 3], q[fold == 3])
        self.assertGreater(np.max(np.abs(p[fold != 3]-q[fold != 3])), 0.)

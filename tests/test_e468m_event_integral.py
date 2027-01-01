import unittest
import numpy as np

from experiments.E4_68M_relations import event_integral as model


class IntegralTest(unittest.TestCase):
    def test_pool(self):
        w = np.array([[[0., 1.], [0., 2.]], [[0., 2.], [0., 1.]]])
        x = np.array([[1.], [-1.]])
        out = model.pool(w, x)
        np.testing.assert_allclose(out[0], 0.)
        np.testing.assert_allclose(out[1], [np.log(4.), -.25, np.log(4.), .25])
        np.testing.assert_allclose(model.pool(w[::-1], x[::-1]), out)
        self.assertFalse(np.allclose(model.pool(w, x[::-1]), out))

    def test_frozen_fold(self):
        x = np.arange(32.).reshape(8, 4, 1)
        fold = np.repeat(np.arange(4), 2)
        y = (x[..., 0] % 3 == 0)
        def predict():
            return model.train(dict(full=x, roll=-x), y, fold, np.arange(8))[0]
        old = predict()
        y[:2] = ~y[:2]
        new = predict()
        for k in old:
            np.testing.assert_array_equal(old[k][:2], new[k][:2])
        with self.assertRaises(ValueError):
            model.train(dict(full=x), y, fold, np.zeros(8))

    def test_ties(self):
        z = np.zeros((4, 40))
        mask = np.ones_like(z, bool)
        picked, span = model.budget(z, mask, np.arange(4), np.arange(4), mask & (np.arange(40) < 1))
        self.assertEqual(span, [0, 4])
        np.testing.assert_array_equal(np.where(picked)[1], [0, 1]*4)

    def test_constant_column(self):
        x = np.ones((2, 4, 2))
        coef, _ = model.fit(x, np.array([[1, 0, 0, 0]]*2))
        np.testing.assert_allclose(coef, [np.log(1./3), 0., 0.], atol=1.e-6)

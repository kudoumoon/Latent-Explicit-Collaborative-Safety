import unittest
import numpy as np
from experiments.E4_67C14_relations.link import proximity, classifier, pool, features


class TestLink(unittest.TestCase):
    def test_synchrony_and_endcaps(self):
        xyz = np.array([[.11, 0., 0.], [.4, .7, 0.]])
        p = np.zeros((2, 5, 2))
        a = np.array([[1., 0.], [0., 0.]])
        d = proximity(xyz, p, a)
        np.testing.assert_allclose(d[0].min(1), [0., .4], atol=1.e-13)
        np.testing.assert_allclose(d[1, 0], .11)
        p[:, :, 0] = np.arange(5)/4.
        np.testing.assert_allclose(proximity(xyz, p, a)[0, 0], .11)
        np.testing.assert_allclose(proximity(xyz, p, a[::-1]), proximity(xyz, p, a)[::-1])

    def test_fit_and_missing_addresses(self):
        x = np.arange(100.)[:, None]
        coef, info = classifier(x, x[:, 0] > 80)
        self.assertGreater(coef[1], 0.)
        self.assertEqual(info['positives'], 19)
        scores = x.reshape(1, 1, -1)
        pooled = pool(scores, (x[:, 0] < 20)[None, :])
        np.testing.assert_allclose(pooled[0, 0, :4], [19., 17.5, 13.5, 9.5])

    def test_unsupported_is_not_static(self):
        x = dict(xyz=np.ones((1, 1, 3)), time=np.array([[-1.]]), score=np.array([[1.]]),
                 support=np.zeros((1, 1, 2)), valid=np.array([[True]]),
                 actions=np.zeros((1, 1, 3)), cv=np.zeros((1, 1, 5, 2)))
        unsupported = features(x, 0, 'cv', None)
        self.assertFalse(unsupported[0, 0, 3:].any())
        self.assertGreater(features(x, 0, 'old', None)[0, 0, 4], 0.)

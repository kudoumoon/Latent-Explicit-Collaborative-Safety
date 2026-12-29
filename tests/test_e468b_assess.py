import unittest

import numpy as np
from scipy.special import expit

from experiments.E4_68B_value import assess as b


class Readout(unittest.TestCase):
    def test_ranking_partition(self):
        pair = [(0, 1), (2, 3), (4, 5), (6, 7), (8, 9)]
        p = np.array([.2, .1, .5, .49, .9, .5, .1, .7, .4, .4])
        r = b.relative(p, pair)
        self.assertEqual([r[k] for k in ('n', 'win', 'below', 'straddle', 'above')],
                         [5, 3, 1, 1, 1])
        y = np.array(['PENETRATION', 'CONTACT']*5)
        self.assertEqual(b.error(p, y)['false_contact'], 2)

    def test_two_links(self):
        p = np.zeros((1, 3))
        np.testing.assert_allclose(b.cumulative(p, False), [[.5, 2/3, .75]])
        np.testing.assert_allclose(b.cumulative(p, True), [[.5, .75, .875]])

    def test_only_paid_center_and_earlier_flags(self):
        x = {'future': np.zeros((336, 3, 9, 3))}
        for key, val in [('neutral', 0.), ('refute', -2.)]:
            for name, shape in [('event', ()), ('source', (9,)), ('q', (9,))]:
                x[key+'_'+name] = np.full((336, 3, 10, *shape), val)
        # Set other replies to large values, which must not appear in decisions.
        x['refute_event'][:, :, 6:] = 100.
        flags = np.zeros((168, 2, 3), bool)
        flags[2, 1, 2] = True
        row = b.decode('set', x, flags)
        np.testing.assert_allclose(row['risk'][2, 1], [.5, .75, .875])
        np.testing.assert_allclose(row['post_risk'][2, 1], [.5, .75, .75+.25*expit(-2)])
        np.testing.assert_allclose(row['post_risk'][~flags], row['risk'][~flags])

    def test_future_reads_only_current(self):
        x = np.full((336, 3, 9, 3), np.nan)
        x[:, 0, :, :2] = [1., 2.]
        p = b.future({'future': x})
        self.assertEqual(p.shape, (168, 2, 2, 9))
        np.testing.assert_allclose(p[:, :, 0], expit(2.))
        np.testing.assert_allclose(p[:, :, 1], expit(1.))

import unittest

import numpy as np

from experiments.E4_68J_evidence import proof as p


def row(f, a):
    f, a = np.array(f), np.array(a)
    r = np.maximum(f, a)
    return dict(fixed=f, active=a, risk=r, unpaired=r, swapped=r)


class TestJProof(unittest.TestCase):
    def test_mixed_heads(self):
        seeds = [row([.8], [.1]), row([.1], [.8]), row([.2], [.2])]
        avg = p.combine(seeds, np.zeros(1), np.ones(1, bool))[-1]
        self.assertAlmostEqual(float(avg['risk'][0]), .6)
        report = p.confusion(avg, {'both': np.ones(1, bool)})['both']
        self.assertEqual((report['mixed'], report['both'], report['missed']), (1, 0, 0))

    def test_paid_only_changes_active_before_max_and_guard(self):
        seed = row([.7, .2, .2], [.8, .8, .8])
        s = np.array([False, True, False])
        out = p.combine([seed]*3, np.full(3, -4.), s)[0]
        np.testing.assert_array_equal(out['paid'], [.7, .2, .2])
        np.testing.assert_array_equal(out['guard'], [True, True, False])
        self.assertTrue(np.all(out['active_paid'] < .2))
        np.testing.assert_array_equal(seed['active'], [.8, .8, .8])

    def test_nonmax_seed_rejected(self):
        r = row([.7], [.3])
        r['risk'] = np.array([.5])
        with self.assertRaisesRegex(ValueError, 'seed max'):
            p.combine([r]*3, np.zeros(1), np.zeros(1, bool))

    def test_owner_partition_and_flips(self):
        f = np.array([1, 0, 1, 0, 0], bool)
        a = np.array([0, 1, 1, 0, 0], bool)
        c = np.array([0, 0, 0, 1, 0], bool)
        g = p.strata(f, a, c)
        np.testing.assert_array_equal(sum(g.values()), np.ones(5))
        self.assertEqual(p.flips(f, a, g)['fixed_only'], [1, 0])
        self.assertEqual(p.flips(f, a, g)['active_only'], [0, 1])

    def test_directed_effect_uses_only_receiver(self):
        orig = np.array([[.9, .5], [.2, .5], [.3, .5]])
        edited = np.array([[.7, .4], [.3, .4], [.7, .6]])
        pairs = (np.array([[0, 0], [1, 2], [0, 0]]),
                 np.array([[0, 0], [1, 2], [0, 0], [1, 1]]),
                 np.array([[1], [2]]))
        d = p.donor_effect(orig, edited, pairs)
        self.assertEqual(d['toward_donor']['positive'], 2)
        self.assertAlmostEqual(d['toward_donor']['mean'], .3)
        self.assertAlmostEqual(d['did']['mean'], .2)
        self.assertAlmostEqual(p.contribution(orig, edited, pairs)['swap']['mean'], .45)


if __name__ == '__main__':
    unittest.main()

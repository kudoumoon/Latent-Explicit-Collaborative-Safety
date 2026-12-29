import unittest

import numpy as np

from experiments.E4_56_flow.paths import Field, interventions


class PathIntegralTests(unittest.TestCase):
    def test_reference_kernel_and_sensitivity(self):
        rng = np.random.default_rng(456)
        x, a = rng.normal(size=(29, 9)), rng.normal(size=(29, 4))
        a[22:] = a[22]
        n = 21
        y = rng.normal(size=n)
        end = x[n:]
        for condition in (True, False):
            head = Field(x[:n], end, y, (a[:n], a[n:]) if condition else None)

            def norm(z):
                z = z-z[:n].mean(0)
                return z/np.sqrt((z[:n]**2).sum()/n)

            def oracle(values):
                whole = norm(np.vstack([x[:n], values]))
                if condition:
                    whole = np.column_stack((whole, norm(a)))/np.sqrt(2)
                d = np.square(whole[:, None]-whole[None, :n]).sum(2)
                k = .5*(whole @ whole[:n].T+np.exp(-d*.5))
                if condition:
                    k = k+1.
                else:
                    k = .25*(k-k.mean(1)[:, None]-k[:n].mean(0)+k[:n].mean())
                return k[n:] @ y

            np.testing.assert_allclose(head.scores, oracle(end), rtol=1e-12, atol=1e-12)
            i, j = np.arange(1, 5), np.arange(4, 8)
            g, err, _, close = head.dual(end, i, j)
            np.testing.assert_allclose(close, 0., atol=1e-12)
            np.testing.assert_allclose(err, 0., atol=1e-12)
            np.testing.assert_allclose(g, head.integral(j, i, 32), atol=1e-12)
            direction = rng.normal(size=end.shape)
            eps = 1e-5
            fd = (oracle(end+eps*direction)-oracle(end-eps*direction))/(2*eps)
            identity = head.integral(i, i, 32)
            np.testing.assert_allclose((identity*direction[i]).sum(1), fd[i], atol=1e-9)
            if condition:
                with self.assertRaises(ValueError):
                    head.integral(np.array([0]), np.array([1]), 32)

    def test_pair_census(self):
        for q in "UV":
            cases = list(interventions("warp", 455101, q))
            self.assertEqual(len({(p["before"], p["after"]) for p in cases}), 12)
            for p in cases:
                slot = int(p["post"] == "far")
                self.assertEqual(p["before"][slot], "X")
                self.assertEqual(p["after"][slot] == q, p["move"] == "on")
                self.assertEqual(p["before"][1-slot], p["after"][1-slot])


if __name__ == "__main__":
    unittest.main()

"""Algebraic fixtures only. These arrays are never used by the study."""
import unittest
import numpy as np

from experiments.E4_56_flow import paired, queries, rollup
from experiments.E4_56_flow.paths import interventions


class FlowAccounting(unittest.TestCase):
    def test_all_children_and_reader_channels(self):
        rng = np.random.default_rng(456)
        v = rng.normal(size=(3, 4, 16, 4, 4, 7, 2))
        v[:, :, :, :, 1:, 6] = 0
        z = rng.normal(size=(3, 181, 4, 2))
        ref = v.sum(2)
        for i, parent in enumerate((109, 110, 133, 134)):
            start = 137+11*i
            for s in range(4):
                for k in range(2):
                    edge = ref[:, i, :, s]
                    z[:, start+s+4*k] = edge[..., 3*k, :]+edge[..., 3*k+1, :]
            z[:, start+8] = ref[:, i, :, 0, 6]
            z[:, parent] = z[:, start:start+11].sum(1)
        self.assertLess(rollup.source_check(z, v).max(), 1e-10)
        y = rollup.split(z)
        src = rollup.add_sources(v)
        for k, name in enumerate(("cross", "same")):
            pref = ("", "same_")[k]
            which = [(r, s) for r in range(4) for s in range(4) if (r == s) == k]
            edges = sum(ref[:, :, r, s] for r, s in which).sum(1)
            for j, prefix in enumerate(("", "pool_")):
                np.testing.assert_allclose(y[prefix+name], edges[:, 3*j:3*j+2].sum((1, 2)), atol=1e-10)
            np.testing.assert_allclose(src[pref+"value_first"]+src[pref+"weight_last"], y[name],
                                       atol=1e-10)
            np.testing.assert_allclose(src[pref+"value_last"]+src[pref+"weight_first"], y[name],
                                       atol=1e-10)
        np.testing.assert_allclose(y["logit_b"]+y["logit_c"], y["total"])
        np.testing.assert_allclose(sum(y[k] for k in ("start", "reg", "cam", "mlp", "round")), y["total"])
        v[0, 0, 1, 3, 0, 1, 1] += 1e-4
        with self.assertRaises(ValueError):
            rollup.source_check(z, v)

    def test_prefix_and_interaction(self):
        rng = np.random.default_rng(456)
        g, h, x, y = rng.normal(size=(4, 113))
        total, inside, head = rollup.alternatives(g @ x, h @ y, h @ x, g @ y)
        self.assertAlmostEqual(inside, .5*(g+h) @ (y-x))
        self.assertAlmostEqual(head, .5*(h-g) @ (x+y))
        self.assertAlmostEqual(total, h @ y-g @ x)
        h0, h1, s0, s1 = rng.random((4, 100))
        a = s0+(1-s0)*h0
        b = s1+(1-s1)*h1
        prefix, step = rollup.cumulative_parts(h0, h1, s0, s1, a, b)
        np.testing.assert_allclose(prefix+step, b-a, atol=1e-12)
        with self.assertRaises(ValueError):
            rollup.cumulative_parts(h0, h1, s0, s1, a, b+.001)

    @staticmethod
    def grid():
        table, interactions, switches = [], [], []
        states = [a+b for a in "UVX" for b in "UVX"]
        for p in paired.P:
            for l in paired.LAYOUT_IDS:
                for q in "UV":
                    for t in range(3):
                        for e in interventions(p, l, q):
                            live = t < 2 or q not in (e["before"][0], e["after"][0])
                            d = dict.fromkeys(paired.STATS, 0.)
                            d["cross"] = (l-455112+t)*(.5 if p == "uniform" else 1.)
                            d["gap_ref"] = .01
                            i = (l-455101+24*paired.P.index(p))*54+3*"UV".index(q)+t
                            left, right = (i+6*states.index(e[k]) for k in ("before", "after"))
                            table.append(dict(**e, left=left, right=right, segment=t,
                                              at_risk=int(live), **d))
                            if e["post"] == "far" and e["move"] == "on" and e["bg"] != "q":
                                z = dict.fromkeys(paired.SWAPS, 0.)
                                base = dict(**e, segment=t, **z)
                                if t == 2:
                                    switches.append(dict(**base, kind="distance", at_risk=1))
                                switches.append(dict(**base, kind="path",
                                                     at_risk=int(t < 2 or e["bg"] == "X")))
                        interactions.append(dict(panel=p, layout=l, query=q, segment=t,
                                                 **dict.fromkeys(paired.INTR, 0.)))
        return table, interactions, switches

    def test_layout_and_eligibility(self):
        table, interactions, switches = self.grid()
        groups = paired.compare(table, interactions, switches)
        self.assertNotIn(("path_r", "last"), groups)
        self.assertIn(("path_X", "last-middle"), groups)
        self.assertEqual(groups["window_both", "last-middle"][2], 4)
        self.assertNotIn(("near_on", "last"), groups)
        self.assertNotIn(("far_off", "last"), groups)
        self.assertIn(("far_off_X", "last"), groups)
        self.assertNotIn(("far_query_r", "last"), groups)
        self.assertIn(("far_query_X", "last"), groups)
        x, cols, size = groups["far_on", "last-middle"]
        self.assertEqual(size, 4)
        np.testing.assert_allclose(x[0, :, cols.index("cross")], 1.)
        np.testing.assert_allclose(x[0, :, cols.index("gap_ref")], .02)
        table.pop()
        with self.assertRaises(ValueError):
            paired.compare(table, interactions, switches)

    def test_exact_draw_reuse(self):
        from unittest.mock import patch
        table, interactions, switches = self.grid()
        cells = paired.compare(table, interactions, switches)
        take = {("far_on", k): cells["far_on", k] for k in ("last", "last-middle")}
        with patch.object(paired, "compare", return_value=take):
            result = paired.bootstrap(table, interactions, switches)
        row, = [r for r in result if r["metric"] == "cross" and r["segment"] == "last"
                and r["panel"] == "warp-uniform"]
        ids = np.random.default_rng(456).integers(0, 24, (10000, 24))
        lo, hi = np.percentile(((np.arange(24)-9.)*.5)[ids].mean(1), [2.5, 97.5])
        np.testing.assert_allclose([row["lo"], row["hi"]], [lo, hi], atol=1e-10)
        v = paired.verdict(result)
        self.assertTrue(v["warp"]["exceeds_reference"])
        self.assertAlmostEqual(v["uniform"]["results"]["last-middle"]["mean"], .5)

    def test_query_indices(self):
        rows, _, _ = self.grid()
        swaps = queries.pair_indices(rows)
        for j in (0, 1):
            np.testing.assert_array_equal(swaps[swaps[:, j], j], np.arange(3456))
        i = next(j for j, r in enumerate(rows) if r["segment"] == 2)
        x = swaps[i, 0]
        self.assertEqual(rows[x]["segment"], 1)
        self.assertEqual(rows[x]["query"], rows[i]["query"])
        rows[0]["left"] += 6
        with self.assertRaises((ValueError, KeyError)):
            queries.pair_indices(rows)

    def test_query_cross_dots(self):
        rng = np.random.default_rng(456)
        bank = rng.normal(size=(9, 3, 24603))
        rows = [dict(i=i % 9, j=(i+1) % 9) for i in range(12)]
        ids = np.arange(24).reshape(12, 2)
        g = {"base": rng.normal(size=(24, 24576)), "offset": rng.normal(size=(24, 27))}
        for key in ("base", "offset"):
            g[key+"_error"] = np.zeros_like(g[key])

        def view(z, t):
            yield 0, z[..., 6144*t:6144*(t+1)]
            if t:
                yield 1, z[..., 24576+9*(t-1):24576+9*t]

        out, err = queries.cross_dots(rows, bank, ids, g, view)
        self.assertEqual(err, 0.)
        for i, r in enumerate(rows):
            delta = bank[r["j"]]-bank[r["i"]]
            for j in range(2):
                val = out[i, j].sum(1)
                np.testing.assert_allclose(val[:, 0], delta[:, :24576] @ g["base"][ids[i, j]])
                np.testing.assert_allclose(val[:, 1], delta[:, 24576:] @ g["offset"][ids[i, j]])
        info = [dict(left=r["i"], right=r["j"]) for r in rows]
        self.assertLess(queries.verify_exchange(info, list(range(12)), ids, bank.sum(1), g, out, 3),
                        1e-7)

    def test_swap_identity(self):
        for a, b, x, y in ((2., 2., 5., 1.), (2., 3., 4., 4.), (7., 7., 8., 8.)):
            d, window, head = rollup.alternatives(a*x, b*y, b*x, a*y)
            if a == b:
                self.assertEqual(head, 0.)
            if x == y:
                self.assertEqual(window, 0.)
            self.assertEqual(d, b*y-a*x)


if __name__ == "__main__":
    unittest.main()

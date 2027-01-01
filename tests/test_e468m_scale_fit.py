import unittest
import numpy as np
from experiments.E4_68M_relations import scale_fit as m


class ScalingTest(unittest.TestCase):
    def test_entry_globals(self):
        import builtins
        import dis
        for op in dis.get_instructions(m.main):
            if op.opname == 'LOAD_GLOBAL':
                self.assertTrue(op.argval in vars(m) or hasattr(builtins, op.argval), op.argval)

    def test_no_validation_scaling(self):
        g = np.arange(24.).reshape(4, 3, 2)
        tr = np.arange(4) < 2
        a, norm = m.features(g, g, tr)
        g[2:] *= 100.
        b, norm2 = m.features(g, g, tr)
        np.testing.assert_array_equal(a[tr], b[tr])
        np.testing.assert_array_equal(norm, norm2)

    def test_origins(self):
        t = np.array([[-1, 3, 2, 0]])
        np.testing.assert_array_equal(m.origins(t, np.array([[True, False, True, True]])),
                                      [[-1, 2, 0, 3]])

    def test_endpoint(self):
        r = np.random.default_rng(7201)
        n, d, p = 43, 5, 7
        h = np.arange(0, 39, 3)
        swaps = np.stack([h, h*0, h+1, h*0], 1)
        alt = np.ones(13, int)
        good = np.arange(13)
        fold = np.r_[np.repeat(np.arange(13)%4, 3), np.arange(4)]
        z = dict(fold=fold, active_block=r.random((n, 34)) < .3, family=fold,
                 swaps=swaps, alt=alt)
        o = dict(active_block=z['active_block'], fixed_block=np.zeros((n, 34), bool),
                 contact=np.zeros((n, 34), bool))
        valid = np.ones((n, p), bool)
        truth = np.ones((39, 34, p), int)
        truth[h, 0, 0] = 0
        fields = r.random((n, 2, 34, 3, p))
        fields[h+1] = fields[h]
        native = r.normal(size=(n, 2, p, d))
        pools = [(fields[:, j]@native[:, k, None]).reshape(n, 34, -1)
                 for j, k in [(0, 0), (1, 0), (0, 1), (0, 0)]]
        masks = m.labels(truth, valid, swaps, alt, good)
        bank = dict(zip(m.obs.VIEWS, pools))
        bank.update(geometry=r.normal(size=(n, 34, 5)), current=r.normal(size=(n, 34, 2)))
        counts = m.learn(z, o, np.arange(n)<39, bank, fields, native, masks, good)
        self.assertEqual(sum(c[0] for c in counts), 39*3)
        report, pairs = m.measure(z, native, fields, truth, *masks, good, o, valid, 6)
        self.assertEqual(len(pairs['full']['cells']), 13)
        self.assertTrue(np.isfinite(z['full']).all())
        self.assertEqual(report['geometry']['first'], 0)
        v = z['full_cells']
        np.testing.assert_allclose(v[:, 0], v[:, 1]+v[:, 2], atol=1.e-10)

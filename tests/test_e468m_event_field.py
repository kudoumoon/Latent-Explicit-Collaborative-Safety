import unittest
import numpy as np
from experiments.E4_68M_relations import event_field as m


class FieldTest(unittest.TestCase):
    def test_entry_globals(self):
        import builtins
        import dis
        for op in dis.get_instructions(m.main):
            if op.opname == 'LOAD_GLOBAL':
                self.assertTrue(op.argval in vars(m) or hasattr(builtins, op.argval), op.argval)

    def test_zero_and_invalid(self):
        p = np.array([[0., 0., .1], [1., 0., 0.], [0., 1., 0.]])
        q = m.query(p, np.array([True, False, True]), p*np.array([1., 1., 0.]))
        np.testing.assert_array_equal(q[..., 1], 0.)
        self.assertLess(q.sum(-1).max(), 1.)
        np.testing.assert_allclose(q[0, 0], q[0, 2])
        self.assertGreater(q[2, 2, 2], q[2, 0, 2])

    def test_common(self):
        a, b = np.eye(3), np.eye(3)[::-1]
        mask = np.eye(3, dtype=bool)[:2]
        z = m.interaction(np.ones((3, 3)), a, b, mask)
        np.testing.assert_array_equal(z[2], 0.)
        self.assertGreater(np.abs(z[0]).sum(), 0.)
        np.testing.assert_array_equal(z[3], z[0])

    def test_unknown(self):
        t = np.ones((2, 2, 4), int)
        t[0, 0] = [0, 0, 1, 1]
        t[1, 1, 1] = 2
        ok = np.ones((2, 4), bool)
        ok[:, -1] = False
        _, mask = m.labels(t, ok, np.array([[0, 0, 1, 0]]), np.array([1]), np.array([0]))
        np.testing.assert_array_equal(mask[0], np.eye(4)[[0, 2]])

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
        index = np.array([(i, f) for i in range(n) for f in range(4)])
        geo = r.random((len(index), p, 4, 34))
        valid = np.ones((n, p), bool)
        truth = np.ones((39, 34, p), int)
        truth[h, 0, 0] = 0
        fields = r.random((n, 2, 34, 3, p))
        fields[h+1] = fields[h]
        native = r.normal(size=(n, 2, p, d))
        pools = [(fields[:, j]@native[:, k, None]).reshape(n, 34, -1)
                 for j, k in [(0, 0), (1, 0), (0, 1), (0, 0)]]
        masks = m.labels(truth, valid, swaps, alt, good)
        m.learn(z, geo, index, np.arange(n), pools, fields[:, 0].sum(-1), fields, native, masks, good)
        report, pairs = m.measure(z, native, fields, truth, *masks, good, o)
        self.assertEqual(len(pairs['full']['cells']), 13)
        self.assertTrue(np.isfinite(z['full']).all())
        self.assertEqual(report['geometry']['first'], 0)
        v = z['full_cells']
        np.testing.assert_allclose(v[:, 0], v[:, 1]+v[:, 2], atol=1.e-10)

    def test_transfer_scorer(self):
        n = 12
        r = np.random.default_rng(7202)
        group = np.arange(n)//3
        y = r.random((n, 34)) < .2
        no = np.zeros_like(y)
        s = dict(group=group, ids=np.arange(n), fold=group, component=group,
                 linked=np.zeros(n, bool), active_block=y, fixed_block=no, contact=no,
                 y=y, base=no, pre=no, coverage=~no)
        x = {k: r.normal(size=(n+39, 34)) for k in (*m.ARMS, 'roll')}
        values = m.transfer_scores(x)
        report = m.ig.evaluate(s, values, np.zeros((n, 34, 3)))
        self.assertEqual(report['changed'], n*34)
        self.assertIn('roll', report['panel'])

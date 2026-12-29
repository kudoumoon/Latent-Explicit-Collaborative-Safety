import unittest

from experiments.E4_67C11_value.audit_score import combined, change, arm


class Accounting(unittest.TestCase):
    def test_no_release(self):
        no = dict(unsupported=None, history=1, current=0)
        self.assertEqual(combined('UNKNOWN', no), ('UNKNOWN', 'REJECT'))
        self.assertEqual(combined('PASS', dict(no, current=1)), ('REJECT', 'REJECT'))
        self.assertEqual(combined('NA', no), ('NA', 'NA'))
        self.assertEqual(combined('PASS', dict(no, unsupported='path')), ('NA', 'NA'))

    def test_scene_equal(self):
        rows = [dict(scene='one', a='PASS', b='REJECT')]*3
        rows += [dict(scene='two', a='UNKNOWN', b='UNKNOWN'),
                 dict(scene='three', a='NA', b='REJECT')]
        tab = change(rows, 'a', 'b', 'REJECT')
        self.assertEqual(tab['pairs']['PASS>REJECT'], 3)
        self.assertEqual(tab['scenes'], 2)
        self.assertEqual(tab['mean'], .5)
        self.assertEqual(tab['leave'], [0., 1.])

    def test_reference(self):
        self.assertEqual(arm(dict(protocol='diverse', family='F4')), 'diverse_ref')

    def test_projection_budget(self):
        from experiments.E4_67C11_value.coverage_score import decompose
        def part(n):
            return dict(cells=4*n, union=dict(seen=3*n, valid=2*n, clear=n),
                        sampled=dict(clear=n), recent=dict(clear=n))
        losses = decompose(part(1), part(1), dict(missing=7, required=8))
        self.assertEqual(sum(losses.values()), 7)
        self.assertEqual(losses['management'], 1)
        with self.assertRaisesRegex(ValueError, 'bound'):
            decompose(part(1), part(1), dict(missing=5, required=8))

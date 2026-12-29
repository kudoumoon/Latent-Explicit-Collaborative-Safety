"""Synthetic unit checks only. No data, trained heads or server access."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from experiments.E4_67C10_evidence import decision_audit as d


class DecisionAuditTest(unittest.TestCase):
    def test_population_and_missing_evidence(self):
        y = np.zeros((2, 1, 34), dtype=int)
        y[0, 0, :5] = [1, 1, 2, 1, 1]
        gate = np.ones_like(y, dtype=bool)
        gate[0, 0, 3] = False
        h = np.zeros_like(gate)
        h[0, 0, :4] = True
        p = np.zeros_like(gate)
        p[0, 0, 5] = True
        support = np.zeros_like(gate)
        support[0, 0, [0, 2, 4]] = True
        hit = support.copy()
        hit[0, 0, 0] = False
        table = d.contingency(y, gate, h, p, support, hit, np.arange(2))
        self.assertEqual(table.sum(), 65)
        self.assertEqual(table[0, 1, 1, 1], 1)
        self.assertEqual(table[0, 2, 0, 0], 1)
        self.assertEqual(table[0, 0, 2, 1], 1)
        report = d.audit(table)
        self.assertEqual(report['disagreement_unresolved'], [1, 1, 0])
        self.assertEqual(report['both_quiet'][1], 1)
        self.assertEqual(report['fixed']['P_switch_H']['total'], [0]*6 + [1, 0, 1])
        hit[1, 0, 0] = True
        with self.assertRaisesRegex(ValueError, 'without D'):
            d.contingency(y, gate, h, p, support, hit, np.arange(2))

    def test_fixed_and_all_rules_against_direct_alerts(self):
        rng = np.random.default_rng(167)
        shape = (4, 3, 34)
        y = rng.integers(3, size=shape)
        gate, h, p, support, local = rng.integers(2, size=(5, *shape)).astype(bool)
        hit = support & local
        valid = (d.LENGTH > 0) & gate
        table = d.contingency(y, gate, h, p, support, hit, np.arange(len(y)))
        report = d.audit(table)

        def count(new, old):
            result = []
            for label in range(3):
                mask = valid & (y == label)
                added = int((mask & new & ~old).sum())
                dropped = int((mask & old & ~new).sum())
                result.extend([added, dropped, added-dropped])
            return result

        expected = {'P_switch_H': (np.where(hit, h, p), p),
                    'H_switch_P': (np.where(hit, p, h), h),
                    'P_add_H': (p | (hit & h), p), 'H_add_P': (h | (hit & p), h),
                    'both_union_vs_P': (p | h, p), 'both_union_vs_H': (p | h, h)}
        for name, (new, old) in expected.items():
            self.assertEqual(report['fixed'][name]['total'], count(new, old))
        for code in range(16):
            new = h & p
            for bit, selected in enumerate([h & hit, h & ~hit, p & hit, p & ~hit]):
                if code & (1 << bit):
                    new |= selected
            self.assertEqual(report['all_vs_P'][code], count(new, p))

    def test_pooled_bound_can_fail_after_excluding_one_scene(self):
        # Over the pooled set H-only hits look useful. In one scene all are false.
        grid = np.zeros((3, 4, 3), dtype=int)
        grid[0, 0, 1] = 8
        grid[1, 0, 0] = 2
        grid[2, 2, 0] = 1
        delta = d.changes(grid, d.P)
        result = d.optimistic(delta, d.FAMILIES['all'])
        self.assertEqual(result['apparent'][5], 0)
        self.assertGreater(result['transfer']['total'][2], 0)
        for i, code in enumerate(result['leave_scene_rules']):
            rest = np.delete(delta, i, axis=0).sum(0)
            self.assertLessEqual(rest[code, 0, 2], 0)
            self.assertEqual(rest[code, 1, 2], rest[rest[:, 0, 2] <= 0, 1, 2].max())
        # CONTACT outcomes must not affect rule selection or tie-breaking.
        grid[:, :, 2] = np.arange(12).reshape(3, 4)
        changed = d.optimistic(d.changes(grid, d.P), d.FAMILIES['all'])
        for name in ['rule', 'leave_scene_rules']:
            self.assertEqual(result[name], changed[name])

    def test_policy_subsets_and_reference_tie(self):
        self.assertEqual(d.FAMILIES['keep_P_without_hit'].tolist(), [8, 9, 12, 13])
        self.assertEqual(sorted(d.FAMILIES['ignore_hit']), [0, 3, 12, 15])
        grid = np.ones((2, 4, 3), dtype=int)
        total = d.changes(grid, d.P).sum(0)
        self.assertEqual(d.choose(total, d.FAMILIES['all']), d.P)

    def test_seal_rejects_failed_and_tampered_inputs(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'exit').write_text('1')
            with self.assertRaisesRegex(ValueError, 'exit'):
                d.sealed(root)
            (root/'exit').write_text('0')
            np.savez(root/'cases.npz', trial=np.arange(3))
            d.save(root/'summary.json', {'synthetic': True})
            d.save(root/'done.json', {'summary': d.sha(root/'summary.json'),
                                      'cases': d.sha(root/'cases.npz')})
            self.assertTrue(d.sealed(root)[1]['synthetic'])
            (root/'summary.json').write_text('{}')
            with self.assertRaisesRegex(ValueError, 'digests'):
                d.sealed(root)


if __name__ == '__main__':
    unittest.main()

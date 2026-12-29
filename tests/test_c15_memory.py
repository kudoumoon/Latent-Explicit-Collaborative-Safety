import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from experiments.E4_67C15_sources import memory as m


def plan(cells, n=3):
    ids = np.arange(12)[:, None]*1560+np.array(cells)
    return np.tile(ids.reshape(1, 144), (n, 1))


def inputs(n=3):
    valid = np.ones((n, 18720), bool)
    return dict(valid=valid, patch_valid=valid.copy(), in_view=valid.copy(), has_score=valid.copy())


def original(n=3):
    left = plan(range(12), n)
    sources = {k: left.copy() for k in (*m.slate.OLD, m.GEO, 'both_spread')}
    for seed in m.SEEDS:
        sources['H_'+seed] += (12+(np.arange(n)[:, None] % 3)*24)
    return sources


def roster():
    g = np.arange(90).reshape(30, 3)
    return dict(groups=g, donors=np.stack([m.shifted(np.arange(90), g, i) for i in (1, 2)]),
                scenes=np.arange(90)//3 % 22, actions=np.zeros((90, 34, 3)))


class Memory(unittest.TestCase):
    def test_boundary_support_and_invalid_first(self):
        a, b = plan(range(12)), plan(range(20, 32))
        e = inputs()
        e['patch_valid'][:, [0, 31]] = False
        e['valid'][:, 0] = False
        keep = m.retain(a, b, e['valid'], e['patch_valid'])
        self.assertEqual(keep[0, 0], 31)
        self.assertNotIn(0, keep[0])
        self.assertNotIn(31, m.mix(a, b)[0][0])
        # Equal offers and invalid addresses still cost a slot.
        same = m.retain(a, a, e['valid'], e['patch_valid'])
        np.testing.assert_array_equal(np.sort(same, 1), a)
        self.assertEqual(same[0, 11], 0)
        with self.assertRaisesRegex(ValueError, 'support'):
            m.retain(a, b, e['valid'], e['in_view'])

    def test_recency_and_same_slot_diversity(self):
        a, b = plan(range(0, 24, 2)), plan(range(24, 48, 2))
        e = inputs()
        x = m.retain(a, b, e['valid'], e['patch_valid'])
        y = m.mix(a, b)[0]
        np.testing.assert_array_equal(x[:, -12:], y[:, -12:])
        self.assertFalse(set(x[0, -24:-12] % 1560) & set(x[0, -12:] % 1560))
        inv = m.inventory({'test': x}, {}, e)['test']
        self.assertEqual(inv['repeated_next_slot'], 0)
        a, b = plan(range(12)), plan(range(12, 24))
        x = m.retain(a, b, e['valid'], e['patch_valid'])
        np.testing.assert_array_equal(np.sort(x[0, -12:] % 1560), np.arange(0, 24, 2))
        self.assertEqual(m.inventory({'test': x}, {}, e)['test']['repeated_in_slot'], 0)

    def test_exact_address_dedup_slot_isolation(self):
        a, b = plan(range(12)), plan(range(6, 18))
        e = inputs()
        x = m.retain(a, b, e['valid'], e['patch_valid'], protect=False, diversify=False)
        np.testing.assert_array_equal(x, m.mix(a, b)[0])
        counts = m.inventory({m.GEO: a, 'b': b, 'test': x}, {'test': 'b'}, e)['test']
        self.assertEqual(counts['discarded'], 3*12*6)
        self.assertEqual(counts['repeated_address'], 3*12*6)
        self.assertEqual(counts['only_geo']+counts['only_second']+counts['both'], 3*144)
        a[0, 0] = 1560
        with self.assertRaisesRegex(ValueError, 'slot'):
            m.retain(a, b, e['valid'], e['patch_valid'])

    def test_peer_only_changes_implicit_nominations(self):
        a, e = original(), inputs()
        e['patch_valid'][0, 47] = False
        donors = np.array([[1, 2, 0], [2, 0, 1]])
        p, pairs = m.schedules(a, e, donors)
        key = 'index_peer1_H_1051'
        self.assertEqual(p[key][0, 0], 47)
        self.assertNotIn(47, p['index_H_1051'][0])
        self.assertNotIn(47, p['index_peer2_H_1051'][0])
        self.assertTrue(m.contains(p[key], p[m.GEO])[0].any())
        self.assertEqual(pairs[key], 'peer1_H_1051')
        a['H_1051'][1] += 120
        other, _ = m.schedules(a, e, donors)
        np.testing.assert_array_equal(other['index_H_1051'][0], p['index_H_1051'][0])
        self.assertFalse(np.array_equal(p[key][0], other[key][0]))

    def test_missing_alarm_proof_and_redundancy(self):
        e = inputs()
        e['has_score'][:, :2] = False
        e['patch_valid'][:, 0] = False
        z = -np.ones((3, 4))
        z[0, 3] = 0.
        proof = np.zeros((3, 4, 18720), bool)
        proof[0, 0, 0] = proof[0, 1, 1] = True
        proof[0, 3, [0, 2, 1560, 8*1560]] = True
        block = z <= 0
        empty = ~block
        x = dict(mask__BLOCK=block, mask__available=proof.any(-1), mask__absent=empty,
                 mask__matched=empty, mask__matched_missing=empty,
                 roles=np.stack((proof.any(-1), empty)),
                 logit__H=z, logit__geo=z, logit__base=z)
        use = m.strata(x, proof, e)
        self.assertEqual(use['unalerted_H'].sum(), 11)
        self.assertEqual(use['unalerted_H_available'].sum(), 2)
        self.assertEqual(use['no_positive'].sum(), 2)
        self.assertEqual(use['no_patch'].sum(), 1)
        counts = m.evidence_counts(proof, plan(range(12)))
        row = m.redundancy(block, *counts)
        self.assertEqual(row, dict(hits=3, addresses=6, excess=3, single_address=2,
                                   within_slot_extra=1, multiple_slots=1, multiple_bands=1,
                                   only_by_band=[2, 0, 0]))
        p, pairs = m.schedules(original(), e, np.array([[1, 2, 0], [2, 0, 1]]))
        unit = np.broadcast_to(np.arange(3)[:, None], z.shape)
        result, raw = m.evaluate(p, pairs, proof, use, unit, np.array([0]))
        self.assertEqual(result['coverage']['unalerted_H'][m.GEO]['hits'], 2)
        self.assertEqual(result['paired']['unalerted_H']['index_H_1051'][m.GEO]['n'], 11)
        np.testing.assert_array_equal(raw['slots__'+m.GEO], counts[1])
        json.dumps(result, allow_nan=False)

    def test_shared_address_and_separate_proofs(self):
        geo = np.array([True, True, True, False, False])
        other = np.array([True, True, False, True, False])
        shared = np.array([True, False, False, False, False])
        kept = np.array([True, False, False, True, False])
        mask = np.ones(5, bool)
        row = m.complement(mask, geo, other, kept, shared)
        self.assertEqual(row['both_disjoint'], dict(available=1, kept=0))
        self.assertEqual(row['only_second'], dict(available=1, kept=1))
        self.assertEqual(row['shared_address'], dict(available=1, kept=1))
        self.assertEqual(row['union'], dict(available=4, kept=2))
        with self.assertRaisesRegex(ValueError, 'bound'):
            m.complement(mask, geo, other, mask, shared)

    def test_seal_preserves_fp64_and_rejects_tamper(self):
        r = roster()
        z = np.linspace(-1., 1., 90*34).reshape(90, 34)
        data = original(90), inputs(90), r, {k: z for k in m.RISK}
        with tempfile.TemporaryDirectory() as folder, patch.object(m, 'load_sources', return_value=data):
            out = Path(folder)
            m.predict(out, None, None, None, None)
            pin = m.digest(out/'done.json')
            (out/'exit').write_text('0\n')
            raw, plans, _ = m.load_seal(out, pin)
            self.assertNotIn('proof', raw)
            self.assertEqual(raw['logit__H'].tobytes(), z.tobytes())
            self.assertIn('index_H_2027', plans)
            with (out/'private.npz').open('ab') as f:
                f.write(b'!')
            with self.assertRaisesRegex(ValueError, 'digest'):
                m.load_seal(out, pin)
        r['donors'][0, 0] = 0
        with self.assertRaisesRegex(ValueError, 'donors'):
            m.roster_check(r)


if __name__ == '__main__':
    unittest.main()

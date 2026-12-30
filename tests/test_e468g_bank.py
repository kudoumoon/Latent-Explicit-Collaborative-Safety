import json
import unittest

import numpy as np

from experiments.E4_68G_relations import bank as b


class BankTests(unittest.TestCase):
    def setUp(self):
        self.y = np.zeros((3, 34), bool)
        self.y[:, :4] = True
        self.contact = np.zeros_like(self.y)
        self.contact[:, 5] = True
        self.p = np.full(self.y.shape, .25)
        self.p[:, 2] = .8
        self.post = self.p.copy()
        self.post[:, :6] = 1 - self.p[:, :6]
        code = np.zeros((3, 4, 34), int)
        center = np.zeros_like(code, bool)
        center[:, :, 4] = True
        code[:, 0, 4] = 1
        code[:, 1, 4] = 2
        code[:, 2, 6] = 1
        use = np.zeros_like(center)
        use[:, 3] = True
        self.book = dict(address=np.tile([1, 4, 2, 0], (3, 1)),
                         trigger=np.tile(np.arange(4), (3, 1)), use=use, code=code,
                         center=center, gap=np.zeros_like(center))
        self.point = np.full((3, 34, 6), .5)
        self.tables = {k: {part: np.zeros_like(self.point, bool)
                           for part in ('center', 'noncenter')} for k in b.SOURCES}

    def test_mask_only_center_conflict_and_keep_local_refutation(self):
        keep = b.plans(self.book, self.point)
        self.assertEqual(tuple(keep), b.POLICIES)
        for key in b.POLICIES:
            self.assertTrue((keep[key].sum(1) == (4 if key == 'four' else 2)).all())
        for k in ('replies', 'joint'):
            np.testing.assert_array_equal(keep[k], keep['first'])
            np.testing.assert_array_equal(keep['gap_'+k], np.tile([0, 1, 1, 0], (3, 1)))
        self.point[:, 7, 2] = .9
        self.point[:, 8, 0] = .9
        # Non-monotone patch IDs. Relation scores must follow purchase rank.
        keep = b.plans(self.book, self.point)
        np.testing.assert_array_equal(keep['relation'], keep['recent'])

    def test_no_swapping_when_trigger_lacks_designated_ticket(self):
        all_four = np.ones((3, 4), bool)
        _, rights, used = b.access(self.book, all_four, 'trigger')
        self.assertTrue(rights[:, 0, 0].all())
        self.assertFalse(used[:, 0].any())
        self.assertEqual(used.sum(), 3)
        self.assertTrue(used[:, 3].all())
        self.assertTrue(b.access(self.book, all_four, 'shared')[2].all())
        all_four[:, 3] = False
        self.assertFalse(b.access(self.book, all_four, 'shared')[2].any())
        self.book['use'][0, 0, 0] = True
        with self.assertRaisesRegex(ValueError, 'quota'):
            b.access(self.book, all_four, 'shared')

    def test_last_evidence_and_risk_are_separate(self):
        self.book['code'][:, 1, 0] = 2
        self.tables['source']['noncenter'][:, :2, 0] = True
        self.tables['source']['center'][:, 1, 3] = True
        self.tables['static']['noncenter'][:, 3, 0] = True
        self.tables['sync']['noncenter'][:, 0, 4] = True
        report, rows = b.score('geometry', self.book, b.plans(self.book, self.point),
                               self.p, self.post, self.y, self.contact, self.tables)
        json.dumps(report, allow_nan=False)
        self.assertEqual(len(rows), 2*len(b.POLICIES)*self.y.size)
        four, first = report['four']['shared'], report['first']['shared']
        self.assertEqual(four['BLOCK']['used'], 12)
        self.assertEqual(four['risk']['recovered'], 9)
        self.assertEqual(four['risk']['new_miss'], 3)
        self.assertEqual(four['risk']['new_false_contact'], 3)
        self.assertEqual(four['risk']['new_false_free'], 3)
        self.assertEqual(four['vs_trigger']['used']['gain'], 99)
        self.assertEqual(four['vs_trigger']['used']['loss'], 0)
        self.assertEqual(first['BLOCK']['source_lost'], 6)
        self.assertEqual(first['BLOCK']['source_last_lost'], 3)
        self.assertEqual(first['BLOCK']['static_last_lost'], 3)
        self.assertEqual(first['low_block']['sync_reuse_only'], 3)
        self.assertEqual(first['low_block']['sync_designated'], 0)
        self.assertEqual(first['low_block']['refuted_with_sync'], 3)
        self.assertEqual(first['low_block']['refuted_block'], 3)
        self.assertEqual(first['all']['used'], 0)
        self.assertEqual(first['risk']['brier_change'], 0.)
        self.assertEqual(first['vs_four']['source_added']['loss'], 3)
        self.assertAlmostEqual(first['vs_four']['risk']['parent_brier_change'][0],
                               -four['risk']['brier_change'])
        for r in rows:
            self.assertEqual(r['used'] + r['withheld'] + r['evicted'], 1)
            if not r['used']:
                self.assertEqual(r['risk'], r['prior'])

    def test_full_arm_must_recover_g6(self):
        report, _ = b.score('value', self.book, b.plans(self.book, self.point),
                            self.p, self.post, self.y, self.contact, self.tables)
        original = dict(one_of_four=dict(updates=dict(posterior=b.outcomes(
            self.post, self.p, self.y, self.contact))), coverage=dict(BLOCK={
                k+'_'+mode: 0 for k in b.SOURCES for mode in ('shared', 'trigger')}))
        b.check_g6(report, original)
        original['coverage']['BLOCK']['sync_trigger'] = 1
        with self.assertRaisesRegex(ValueError, 'evidence'):
            b.check_g6(report, original)
        original['one_of_four']['updates']['posterior']['brier'] += .1
        with self.assertRaisesRegex(ValueError, 'outcome'):
            b.check_g6(report, original)

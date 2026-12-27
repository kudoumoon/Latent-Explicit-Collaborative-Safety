import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from experiments.E4_67C15_sources import donor as d


def inputs():
    m = d.m
    left = np.tile((1560*np.arange(12)[:, None]+np.arange(12)).ravel(), (3, 1))
    originals = {k: left.copy() for k in (*m.slate.OLD, m.GEO, 'both_spread')}
    for i, name in enumerate(('H_1051', 'H_2027', 'both_spread')):
        originals[name] += 12+100*i+24*np.arange(3)[:, None]
    valid = np.ones((3, 18720), bool)
    b = dict(valid=valid, patch_valid=valid.copy(), donors=np.array([[1, 2, 0], [2, 0, 1]]))
    b['patch_valid'][0, [47, 247]] = False
    plans, pairs = m.schedules(originals, b, b['donors'])
    return b, plans, pairs


class Donor(unittest.TestCase):
    groups = np.arange(12).reshape(3, 4).T
    scenes = np.tile([19, 19, 7, 21], 3)

    def test_recipient_support_and_proof(self):
        b, plans, _ = inputs()
        slates = d.schedules(plans, **b)
        self.assertEqual(set(slates), set(d.BLOCK))
        for key, cell in [('index_H_1051', 47), ('index_geo', 247)]:
            self.assertEqual(slates[key][0, 1, 0], cell)
            self.assertNotIn(cell, slates[key][0, 0])
            self.assertNotIn(cell, slates[key.replace('index', 'mix')][0, 1])
        proof = np.zeros((3, 4, 18720), bool)
        proof[0, 1, [47, 46]] = True
        counts = d.count(proof, slates['H_1051'])
        self.assertEqual(counts.shape, (3, 3, 4))
        self.assertEqual(counts.sum(), 2)
        self.assertEqual(counts[0, 1, 1], 2)
        plans['mix_peer2_H_1051'][0, :2] = plans['mix_peer2_H_1051'][0, 1::-1]
        with self.assertRaisesRegex(ValueError, 'B1 peer'):
            d.schedules(plans, **b)

    def test_parent_peer_local_and_equal_donor_scenes(self):
        hits = np.zeros((12, 12, 1), bool)
        hits[0, [0, 4, 1], 0] = True
        hits[2, self.scenes == 19] = True
        r = d.rates(hits, self.groups, self.scenes)
        self.assertEqual(r['own'][0, 0, 0], 1)
        self.assertEqual(r['peer'][0, 0, 0], .5)
        self.assertEqual(r['other'][0, 0, 0], 1/3)
        self.assertTrue(np.isnan(r['other'][2, 0, 0]))
        self.assertEqual(r['cross'][0, 0, 0], 0)
        # Six positive donors in one scene, three negative donors in another.
        np.testing.assert_allclose(r['cross'][2, 0], [.5, .5, 0, 1])

    def test_hierarchy_paired_differences_and_empty_subset(self):
        counts = {k: np.zeros((12, 12, 3), np.uint8) for k in d.BLOCK}
        counts['H_1051'][0, 0] = 1
        counts['both_spread'][0, 4] = 1
        mask = np.zeros((12, 3), bool)
        mask[0] = True
        mask[[4, 1, 2], 0] = True
        use = dict(BLOCK=mask, single=mask & (self.scenes[:, None] == 7))
        report = d.report(counts, use, self.groups, self.scenes)
        out = report['all']['BLOCK']
        self.assertEqual((out['n'], out['histories'], out['groups'], out['scenes']), (6, 4, 3, 2))
        delta = out['methods']['H_1051_minus_geo']['own_minus_peer']
        self.assertEqual(delta['total'], 4.5)
        self.assertEqual(delta['macro'], .1875)
        self.assertEqual(delta['leave'], [0., .375])
        local = report['repeated_scene']
        self.assertEqual(local['BLOCK']['n'], 5)
        self.assertNotIn('leave', local['BLOCK']['methods']['H_1051']['own'])
        self.assertEqual(local['single']['methods'], {})
        json.dumps(report, allow_nan=False)

    def test_joint_leave_includes_donor_only_scene(self):
        hits = np.zeros((12, 12, 1), bool)
        hits[:, self.scenes == 21] = True
        rates = d.rates(hits, self.groups, self.scenes)
        mask = (self.scenes != 21)[:, None]
        unit = np.argsort(self.groups.ravel())[:, None]
        row = d.metric(rates['cross'], mask, unit, self.scenes[self.groups[:, 0]])
        self.assertEqual(row['macro'], .5)
        self.assertEqual(row['leave'], [.5, .5])
        self.assertEqual(row['leave_both'], [0., 1.])

    def test_bad_pin_and_failed_scoring_keep_prior_seal(self):
        with self.assertRaisesRegex(ValueError, 'B1 pin'):
            d.main(None, None, 'wrong', None, None)
        with tempfile.TemporaryDirectory() as root, patch.object(d.m, 'load_seal', return_value=inputs()):
            out = Path(root)
            with patch.object(d.m, 'truth', return_value=({}, None)), \
                    patch.object(d.m, 'strata', return_value={'BLOCK': np.array([True])}):
                with self.assertRaisesRegex(ValueError, 'B2 population'):
                    d.main(out, None, d.B1, None, None)
            with np.load(out/'slates.npz', allow_pickle=False) as f:
                self.assertEqual(set(f.files), set(d.BLOCK))
            self.assertFalse((out/'done.json').exists())
            with self.assertRaises(FileExistsError):
                d.main(out, None, d.B1, None, None)


if __name__ == '__main__':
    unittest.main()

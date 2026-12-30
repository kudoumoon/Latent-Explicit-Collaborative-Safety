import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from experiments.E4_68L_evidence import dual as d


class Dual(unittest.TestCase):
    def setUp(self):
        # 0 original, 1 STOP. Only 2 and 3 are distinct equal-length alternatives.
        self.action = np.tile([[0., 1.], [0., 0.], [1., 0.], [-1., 0.],
                               [0., 2.], [0., 3.]], (3, 1, 1))
        self.f = np.full((3, 6), 'FREE', dtype='<U7')
        self.m = self.f.copy()
        self.f[:, 2] = 'BLOCK'
        self.m[0, [0, 2, 3, 4]] = 'BLOCK'
        self.m[1, 5] = 'BLOCK'
        self.m[1, 3] = 'CONTACT'
        self.m[2, 2] = 'REVIEW'

    def test_siblings_and_directions(self):
        pairs, quads = d.enumerate_cases(self.f, self.m, self.action)
        self.assertEqual([p['release'] for p in pairs], [True, False])
        self.assertTrue(all((q['h_from'], q['h_to']) == (0, 1) for q in quads))
        self.assertEqual({k: [x['b'] for x in v] for k, v in d.layers(quads).items()},
                         dict(either=[0, 3, 4, 5], reverse=[5], same=[0, 3, 4],
                              expanded=[3, 4], strict=[3]))
        self.action[1, 0, 1] += 1
        with self.assertRaisesRegex(ValueError, 'candidate order'):
            d.enumerate_cases(self.f, self.m, self.action)

    def test_no_match_no_substitution(self):
        self.m[0, 3] = 'REVIEW'
        pairs, quads = d.enumerate_cases(self.f, self.m, self.action)
        self.assertEqual(len(pairs), 2)
        self.assertEqual(d.layers(quads)['strict'], [])
        self.m[1, 2] = 'BLOCK'
        pairs, quads = d.enumerate_cases(self.f, self.m, self.action)
        self.assertFalse(any(p['release'] for p in pairs))
        self.assertEqual(quads, [])

    def test_censored_and_ambiguous_intervals(self):
        fixed = np.tile([[.01, np.inf], [-.02, -.002]], (3, 1, 1))
        active = np.tile([[-.001, .001], [-.003, -.001]], (3, 1, 1))
        z = np.minimum(fixed, active)
        target = dict(gap=z[..., 0], gap_upper=z[..., 1], y=z[..., 1] < -.001,
                      contact=z[..., 0] >= -.001)
        f, m, y = d.classify(dict(fixed=fixed, active=active), target)
        self.assertEqual(f[0].tolist(), ['FREE', 'BLOCK'])
        self.assertEqual(m[0].tolist(), ['CONTACT', 'REVIEW'])
        self.assertEqual(y[0].tolist(), ['CONTACT', 'BLOCK'])
        fixed[0, 0, 1] = .03
        with self.assertRaisesRegex(ValueError, 'fixed interval'):
            d.classify(dict(fixed=fixed, active=active), target)

    def test_same_time_patch_and_half(self):
        old = np.ones((1, 1, 4, 2, 2), bool)
        book = dict(ids=np.array([[7, 8, 9, 10]]), old=old, drop=~old,
                    **{k: ~old[..., 0] for k in ('hit', 'refute', 'unknown', 'now')})
        book['drop'][0, 0, 0, 1, 1] = True
        picks = [2*d.score.SIZE+7]
        r = d.receipts(book, 0, 0, picks, {(0, 0, 36, 7)})
        self.assertEqual(r['drops'], [[42, 7, 1]])
        self.assertFalse(r['drop_marked'] or r['drop_nominated'])
        self.assertTrue(r['retains'])
        book['drop'][0, 0, 0, 0, 0] = True
        r = d.receipts(book, 0, 0, picks, {(0, 0, 36, 7)})
        self.assertTrue(r['drop_marked'] and r['drop_nominated'])

    def test_joins_and_missing_proxy(self):
        q, = d.layers(d.enumerate_cases(self.f, self.m, self.action)[1])['strict']
        rows = {}
        for key, state in zip(d.keys(q), ['BLOCK']*3+['CONTACT'], strict=True):
            rows[key] = dict(h=key[0], state=state, warning={k: state == 'BLOCK' for k in d.METHODS},
                             proxy='missing', rank=None, drops=[], marked_sites=[],
                             drop_marked=False, drop_nominated=False, hit=False,
                             refute=False, unknown=False)
        rows[0, 2].update(drops=[[36, 7, 1]], retains=False, proxy='active')
        rows[0, 3].update(drops=[[36, 7, 0]], retains=True, proxy='active', rank=1)
        joined = d.joined(q, rows)
        self.assertFalse(joined['overlap']['same_site_half_h'])
        self.assertFalse(joined['overlap']['both_active_proxies'])
        result = d.summarize([joined], rows)
        self.assertEqual(result['verdict']['I8']['all_correct'], 1)
        self.assertEqual(result['roles']['ha']['proxy']['active']['available5'], 0)
        self.assertEqual(result['roles']['hb']['proxy']['active']['hit4'], 1)
        rows[0, 3]['drops'][0][-1] = 1
        self.assertTrue(d.joined(q, rows)['overlap']['same_site_half_h'])

    def test_private_manifest(self):
        with TemporaryDirectory() as directory:
            path = Path(directory)/'rows.jsonl'
            receipt = d.private(path, [dict(h=0, state=self.f[0, 0])])
            self.assertEqual(receipt['sha256'], d.digest(path))
            self.assertEqual(path.stat().st_mode & 0o777, 0o600)
            self.assertEqual(json.loads(path.read_text())['state'], 'FREE')
            with self.assertRaises(FileExistsError):
                d.private(path, [])


class ReceiptEncoding(unittest.TestCase):
    def test_half_is_serializable(self):
        book = {k: np.zeros((1, 1, 4, 2, 2), bool)
                for k in ('drop', 'old', 'now', 'hit', 'refute', 'unknown')}
        book['ids'] = np.arange(4).reshape(1, 4)
        book['old'][0, 0, 0, 1, 0] = book['drop'][0, 0, 0, 1, 0] = True
        self.assertEqual(json.loads(json.dumps(d.receipts(book, 0, 0, [], set())))['drops'], [[36, 0, 1]])


if __name__ == '__main__':
    unittest.main()

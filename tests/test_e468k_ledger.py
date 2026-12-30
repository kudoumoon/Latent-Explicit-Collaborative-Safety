import json
import unittest

import numpy as np
import torch

from experiments.E4_68K_relations import ledger as l
from experiments.E4_68K_relations.readout import pool


class Ledger(unittest.TestCase):
    def test_partial_logit_reconstruction(self):
        rng = np.random.default_rng(5)
        site, vote = rng.normal(size=(2, 13))
        pair, mass, lift = rng.random(13), rng.random(13), rng.random((4, 13))
        lift[2] = 0.
        valid = mass > .6
        beta = rng.normal(size=16)
        ids = np.array([2, 0, 8, 5])
        result = l.decompose(site, vote, pair, mass, valid, lift, beta, ids)
        content = np.stack([np.tanh(vote), np.log1p(pair), mass, valid])
        ref = pool(*[torch.from_numpy(x[None]) for x in (site, content, lift)])
        np.testing.assert_allclose(result['local_total'], (ref.numpy()*beta).reshape(4, 4))
        np.testing.assert_array_equal(np.asarray(result['nominated_terms'])[:, 2], 0.)
        rest = np.setdiff1d(np.arange(13), ids)
        other = l.decompose(site, vote, pair, mass, valid, lift, beta, rest)
        np.testing.assert_allclose(np.sum(result['nominated_terms'], 0) +
                                   np.sum(other['nominated_terms'], 0), result['local_total'])

    def test_missing_centre_still_nominated_and_last_links_to_36(self):
        n = 5*l.SIZE
        public = dict(valid=np.ones((1, n), bool), when=np.zeros((1, 1, n)),
                      distance=np.zeros((1, 1, n)))
        public['valid'][0, 0] = False
        edge = dict(index=np.full((1, 5, l.SIZE, 4), -1), weight=np.zeros((1, 5, l.SIZE, 4)),
                    mass=np.zeros((1, n)), lift=np.zeros((1, 1, 4, n)))
        edge['index'][0, -1, -1, 0] = 123
        edge['weight'][0, -1, -1, 0] = edge['mass'][0, -1] = .4
        item = l.nomination(0, 1., public, edge, 0, 0, 0)
        self.assertIsNone(item['arrival'])
        self.assertFalse(item['valid'])
        item = l.nomination(n-1, 1., public, edge, 0, 0, 0)
        self.assertEqual(item['links'], [dict(frame=36, patch=123, weight=.4, valid=True)])
        json.dumps(item, allow_nan=False)

    def test_only_same_ticket_and_time_changes(self):
        public = dict(center=np.ones((1, 1, 4, 2, 3), bool), ids=np.arange(4)[None])
        book = {key: np.ones((1, 1, 4, 2), bool) for key in l.BITS}
        book['drop'] = np.zeros((1, 1, 4, 2, 2), bool)
        book['drop'][0, 0, 2, 1, 0] = True
        keep = public['center'].copy()
        keep[0, 0, 2, 1, 0] = False
        data = l.tickets(public, book, keep, 0, 0)
        self.assertEqual(data[2]['after'], [[True]*3, [False, True, True]])
        self.assertTrue(data[2]['unknown'][1])
        data[1]['after'][0][0] = False
        self.assertTrue(keep[0, 0, 1, 0, 0])
        keep[0, 0, 2, 1, 2] = False
        with self.assertRaisesRegex(ValueError, 'withdrawal'):
            l.tickets(public, book, keep, 0, 0)


if __name__ == '__main__':
    unittest.main()

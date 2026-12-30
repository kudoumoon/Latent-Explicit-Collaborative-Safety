"""Synthetic row-level matching checks. No observations are read."""
import unittest
import numpy as np

from experiments.E4_68G_relations import surface_cases as audit


class Audit(unittest.TestCase):
    def test_contrasts_and_ties(self):
        action = np.zeros((3, 4, 3))
        action[:, 2, 0] = 1.
        action[:, 3, 1] = -1.
        y = np.zeros((3, 4), bool)
        y[0, 2] = y[1, 3] = True
        hit = np.zeros_like(y)
        hit[0, 2] = True
        risks = dict(signal=y.astype(float), null=np.zeros_like(y, float))
        results = audit.margins(audit.contrasts(action, y, risks, hit), risks)
        for key, size in [('history', 4), ('action', 2)]:
            self.assertEqual(results[key]['all']['wins']['signal'], size)
            self.assertEqual(results[key]['all']['ties']['null'], size)
            self.assertEqual(results[key]['located']['n'], size//2)
        action[2, 2, 0] *= -1
        with self.assertRaises(ValueError):
            audit.contrasts(action, y, risks, hit)

    def test_legal_contact(self):
        rows = audit.change(np.array([.5, .6, .4]), np.array([.2, .7, .5]),
                            np.array([1, 0, 0], bool), np.array([0, 0, 1], bool))
        self.assertEqual(rows['contact']['raised'], 1)
        self.assertEqual(rows['free']['raised'], 0)
        self.assertEqual(rows['block']['cleared'], 1)

    def test_response_integrity(self):
        a = np.array([[True, False]])
        values = np.array([[.5, .4]])
        rows = [dict(stage='one_of_four', method='value', h=0, d=i, block=int(a[0, i]),
                     contact=0, patch=0, rank=1, prior=values[0, i], posterior=.7,
                     response=3 if not i else 0, missing=0, border=0) for i in range(2)]
        bank = dict(hit=a[..., None], refute=a[..., None])
        record = audit.physical(rows, values, a, a & False, bank)
        self.assertEqual(record['code'].tolist(), [[3, 0]])
        rows[0]['response'] = 2
        with self.assertRaises(ValueError):
            audit.physical(rows, values, a, a & False, bank)

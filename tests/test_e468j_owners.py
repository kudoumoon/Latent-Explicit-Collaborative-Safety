import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

import numpy as np

from experiments.E4_68J_evidence import owners


def example():
    rows = [dict(fixed_gap_m=[.1, None], active_gap_m=[.02, .03],
                 gap_m=[.02, .03], labels=dict(lecs='FREE')) for _ in range(102)]
    ref = {k: v.reshape(3, 34) for k, v in owners.physical(rows).items()}
    return rows, ref


class TestOwners(unittest.TestCase):
    def test_existing_run_refuses_clobber(self):
        with TemporaryDirectory() as folder:
            out = Path(folder)
            (out / "done.json").write_bytes(b"original")
            with self.assertRaises(FileExistsError):
                owners.main(out, out, out / "target")
            self.assertEqual((out / "done.json").read_bytes(), b"original")
            self.assertFalse((out / "owners.npz").exists())

    def test_exact_band_review_and_censoring(self):
        values = np.array([[-.002, -.0011], [-.002, -.001], [-.001, .001],
                           [.001, .002], [.0011, np.inf]])
        self.assertEqual(owners.states(values).tolist(),
                         ['BLOCK', 'REVIEW', 'CONTACT', 'REVIEW', 'FREE'])
        for bounds in ([.01, None], [0., -.001], [np.nan, 0.], [0., np.inf]):
            with self.assertRaises(ValueError):
                owners.interval(bounds, 'active')

    def test_fixed_bounds_keep_original_slack(self):
        rows, ref = example()
        rows[0]['fixed_gap_m'] = [.09, .12]
        data, report = owners.extract(rows, ref)
        self.assertEqual(report['fixed_unequal'], 1)
        self.assertEqual(report['fixed_censored'], 101)
        self.assertEqual(data['fixed'].dtype, np.float64)
        self.assertEqual(data['fixed'][:, 0].tolist(), [[.09, .12], [.1, np.inf], [.1, np.inf]])
        rows[34]['fixed_gap_m'] = [.13, None]
        with self.assertRaisesRegex(ValueError, 'disjoint'):
            owners.extract(rows, ref)

    def test_joint_true_even_if_source_unresolved(self):
        rows, ref = example()
        rows[0].update(active_gap_m=[-.002, -.001], fixed_gap_m=[-.004, -.003],
                       gap_m=[-.004, -.003], labels=dict(lecs='BLOCK'))
        for h in (1, 2):
            rows[h*34].update(fixed_gap_m=[-.004, -.003], gap_m=[-.004, -.003],
                              labels=dict(lecs='BLOCK'))
        with self.assertRaisesRegex(ValueError, 'F mismatch'):
            owners.extract(rows, ref)
        ref = {k: v.reshape(3, 34) for k, v in owners.physical(rows).items()}
        _, report = owners.extract(rows, ref)
        self.assertEqual(report['cross']['BLOCK/REVIEW'], 1)
        rows[0]['fixed_gap_m'] = [-.005, -.003]
        with self.assertRaisesRegex(ValueError, 'minimum'):
            owners.extract(rows, ref)

    def test_history_and_dispatch_join(self):
        hist = [dict(history_key=str(i), request_key=str(i), parent_key='p',
                     query_frame=48, split='train', family='F3') for i in (2, 0, 1)]
        req = [dict(history_key=str(i), request_key=str(i),
                    candidates=[dict(candidate_key=f'{i}-{j}', bank_row=j, dispatch_idx=j)
                                for j in reversed(range(34))]) for i in range(3)]
        truth = [dict(candidate_key=c['candidate_key']) for r in req for c in r['candidates']]
        pack = Mock()
        payload = [dict(histories=hist), dict(requests=req), dict(rows=truth)]
        pack.read.side_effect = payload
        _, keys, rows = owners.group(pack, 1)
        self.assertEqual(keys, ['2', '0', '1'])
        self.assertEqual(rows[0]['candidate_key'], '2-0')
        self.assertEqual(rows[-1]['candidate_key'], '1-33')
        truth[-1]['candidate_key'] = 'wrong'
        pack.read.side_effect = payload
        with self.assertRaisesRegex(ValueError, 'candidate join'):
            owners.group(pack, 1)


if __name__ == '__main__':
    unittest.main()

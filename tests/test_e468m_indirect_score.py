"""M25 synthetic checks for the offline rank audit. No training or archived labels."""
from itertools import permutations
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from experiments.E4_68M_relations import indirect_score as sc


def fixture():
    n, width = sc.SHAPE
    ids = np.arange(n)*2
    fold = np.arange(n) % 4
    linked = np.arange(n) < 4
    quiet = np.zeros(sc.SHAPE, bool)
    quiet[:4] = quiet[4:8, :5] = True
    fixed, active, contact = (np.zeros_like(quiet) for _ in range(3))
    fixed[:4, 2] = fixed[4:8, 2] = True
    active[:4, 0] = active[4:8, 2] = True
    contact[:4, 7] = True
    labels = dict(ids=ids, fold=fold, linked=linked, quiet=quiet, y=fixed | active,
                  contact=contact, fixed_block=fixed, active_block=active)
    action = np.zeros((*sc.SHAPE, 3))
    action[..., 0] = np.arange(width)
    action[:, [0, 1, 3, 4, 5, 6, 7], 0] = -2.
    action[:, 4, 0] = -2.000004
    action[:, 5, 0] = -2.000006
    action[:, 6, 0] = 2.   # Duplicate of action 2.
    scores = np.zeros(sc.SHAPE)
    scores[:4, 3] = -1.
    scores[:4, 4] = 1.
    scores[:4, 2] = 1.
    scores[4:8, 3] = 1.
    scores[4:8, 5] = 100.  # Already reported, highest score.
    scores[np.arange(4), [2, 0, 3, 7]] = 5.
    fit = dict(ids=ids.copy(), fold=fold.copy(), length=np.linalg.norm(action, axis=-1),
               action=action, score=scores, tied=np.ones_like(scores))
    return fit, labels


class IndirectScore(unittest.TestCase):
    def test_selection_per_fold_with_no_subgroup_rerank(self):
        fit, owners = fixture()
        result = sc.report(fit, owners, ['score'])
        all_rows = result['panels']['all']
        self.assertEqual(all_rows['quiet']['n'], 156)
        stats = all_rows['methods']['score']
        # Each fold has 39 silent cases, hence floor(1.95) = 1, not floor(7.8) pooled.
        self.assertEqual([stats[k]['n'] for k in ('top1', 'top5', 'top10')], [0, 4, 12])
        self.assertEqual(result['top5_cases']['score'], [[0, 2], [2, 0], [4, 3], [6, 7]])
        primary = stats['top5']
        self.assertEqual([primary[k] for k in ('danger', 'fixed', 'active', 'free', 'contact')],
                         [2, 1, 1, 1, 1])
        self.assertEqual(primary['original']['danger'], 1)
        self.assertEqual(primary['danger_range'], [2, 2])
        remote = result['panels']['remote']
        self.assertEqual(remote['quiet']['both'], 4)
        self.assertEqual(remote['methods']['score']['top5']['n'], 0)
        for k in sc.FOLDS:
            self.assertEqual(result['panels'][f'fold{k}']['methods']['score']['top5']['n'], 1)
        for tag, budget in [('roc1', 0), ('roc5', 4)]:
            self.assertEqual(stats[tag]['free'], budget)
        self.assertEqual(stats['roc1']['contact'], 1)

    def test_pairs_both_quiet_alt_distinct_free_and_strict(self):
        fit, owners = fixture()
        *_, quiet, labels, action, length = sc.align(fit, owners)
        h, a, b = sc.alternatives(quiet, labels, action, length)
        self.assertEqual(list(zip(h, a, b)), [(j, 2, i) for j in range(8) for i in (3, 4)])
        # Exclude an already reported FREE and an already reported danger.
        quiet[0, 3] = quiet[2, 2] = False
        result = sc.report(fit, owners, ['tied', 'score'])
        methods = result['panels']['all']['methods']
        self.assertEqual(methods['tied']['pairs'], dict(n=13, histories=7, win=0, tie=13, loss=0))
        self.assertEqual(methods['score']['pairs'], dict(n=13, histories=7, win=3, tie=6, loss=4))

    def test_ties_share_hash_order_and_keep_ranges(self):
        fit, owners = fixture()
        fit['score'] = fit['tied']+1
        result = sc.report(fit, owners, ['tied', 'score'])
        self.assertEqual(result['top5_cases']['tied'], result['top5_cases']['score'])
        top = result['panels']['all']['methods']['tied']
        self.assertEqual(top['top5']['danger_range'], [0, 4])
        self.assertEqual(top['roc5']['danger_range'], [0, 12])
        self.assertEqual(result['boundaries']['tied']['0']['top5'],
                         dict(score=1., above=0, size=39, taken=1))
        # The same identities must order the same way if the storage order changes.
        ids = owners['ids']
        def sequence(rows):
            orders = sc.rankings(fit['score'][rows], fit['fold'][rows], owners['quiet'][rows],
                                 sc.tie_keys(ids[rows], 34))
            return [[(ids[rows][i//34], i%34) for i in order] for order in orders]
        self.assertEqual(sequence(slice(None)), sequence(slice(None, None, -1)))

    def test_tie_bounds_match_all_permutations_including_subgroups(self):
        values = np.array([3, 2, 2, 2, 2, 1])
        free = np.array([0, 1, 0, 0, 1, 0], bool)
        danger = np.array([1, 0, 1, 0, 0, 1], bool)
        for roc in (True, False):
            for budget in ([0, 1] if roc else range(6)):
                actual, bounds = [], []
                for middle in permutations(range(1, 5)):
                    order = np.array([0, *middle, 5])
                    n = np.flatnonzero(free[order])[budget] if roc else budget
                    row = sc.boundary(values, n, roc)
                    actual.append(int(danger[order[:n]].sum()))
                    bounds.append(sc.hit_range(order, row, danger, roc))
                self.assertEqual(set(bounds), {(min(actual), max(actual))})

    def test_reject_misaligned_inputs(self):
        f, o = fixture()
        for table, key, value, message in (
                (f, 'fold', np.roll(f['fold'], 1), 'fold'), (f, 'ids', f['ids'][::-1], 'order'),
                (o, 'fixed_block', o['active_block'], 'physical'), (o, 'contact', o['y'], 'physical'),
                (f, 'length', f['length']+1., 'length'), (f, 'score', f['score'][:, :-1], 'OOF'),
                (f, 'score', np.where(o['quiet'], f['score'], np.nan), 'OOF')):
            with self.subTest(key=key), patch.dict(table, {key: value}):
                with self.assertRaisesRegex(ValueError, message):
                    sc.report(f, o, ['score'])

    def test_pins_cases_and_new_receipt(self):
        f, o = fixture()
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            owners, fit = out/'owners', out/'fit'
            pins = {}
            for path, records in [(owners, o), (fit, f)]:
                path.mkdir()
                np.savez(path/'cases.npz', **records)
                meta = dict(data=sc.wide.DATA, files={'cases.npz': sc.digest(path/'cases.npz')})
                if path == fit:
                    meta.update(owners=pins[owners], methods=['score'])
                (path/'done.json').write_text(json.dumps(meta))
                pins[path] = sc.digest(path/'done.json')
            (out/'dependencies').write_text(''.join(f"{d}  {p/'done.json'}\n" for p, d in pins.items()))
            with self.assertRaisesRegex(ValueError, 'owner receipt'):
                sc.receipts(out, fit, owners)
            with patch.object(sc, 'OWNERS', pins[owners]):
                sc.main(out, fit, owners)
                result = json.loads((out/'done.json').read_bytes())
                self.assertEqual(result['fit'], pins[fit])
                with self.assertRaises(FileExistsError):
                    sc.main(out, fit, owners)
                (fit/'cases.npz').write_bytes(b'changed')
                with self.assertRaisesRegex(ValueError, 'cases hash fit'):
                    sc.receipts(out, fit, owners)
                (owners/'done.json').write_bytes(b'changed')
                with self.assertRaisesRegex(ValueError, 'reference receipt'):
                    sc.receipts(out, fit, owners)


if __name__ == '__main__':
    unittest.main()

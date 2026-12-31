"""M26 synthetic audits. No model, experiment inputs or archived labels."""
from itertools import combinations, product
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from experiments.E4_68M_relations import relative_budget as rb


def fixture():
    shape = rb.judge.SHAPE
    ids = 7 + 3*np.arange(shape[0])
    fold = np.arange(shape[0]) % 4
    quiet = np.zeros(shape, bool)
    quiet[:8, :21] = True  # Two slots per fold.
    fixed = np.zeros_like(quiet)
    fixed[:, [2, 5, 7]] = True
    contact = np.zeros_like(quiet)
    contact[:, 4] = True
    owners = dict(ids=ids, fold=fold, linked=np.arange(len(ids)) < 4, quiet=quiet, y=fixed,
                  contact=contact, fixed_block=fixed, active_block=np.zeros_like(quiet))
    action = np.zeros((*shape, 3))
    action[..., 0] = np.arange(shape[1])
    action[:, 2:8, 0] = [1., -1., 1., 1., 1.000004, -1.]
    action[:, 8, 0] = 1.000006
    action[:, 22, 0] = 1.
    base = np.zeros(shape)
    base[0, :2] = 5.
    base[1, 2:4] = base[2, 4:6] = base[7, 2:4] = 4.
    new = np.zeros(shape)
    new[1, [5, 7]] = new[2, [3, 6]] = new[7, [4, 7]] = 8.
    new[:, [8, 22]] = 20.  # Different length or not silent.
    fit = dict(ids=ids, fold=fold, action=action, length=np.linalg.norm(action, axis=-1))
    fit.update({m: base if m in rb.BASE else new for m in rb.METHODS})
    return fit, owners


class RelativeBudget(unittest.TestCase):
    def test_separate_replay_and_same_history_reallocation(self):
        fit, owners = fixture()
        prior = rb.judge.report(fit, owners, rb.BASE)['top5_cases']
        result = rb.report(fit, owners, prior)
        locked = result['locked']
        self.assertEqual(locked['cases']['rel_hy'],
                         [[7, 0], [7, 1], [10, 5], [10, 7], [13, 3], [13, 6], [28, 4], [28, 7]])
        self.assertTrue(all(a == 8 for h, a in result['top5_cases']['rel_hy']))
        panels = locked['panels']
        all_rows = panels['all']
        self.assertEqual(all_rows['methods']['rgbd']['replaced'], 0)
        self.assertEqual(all_rows['oracle']['movable'], 3)
        self.assertEqual(all_rows['oracle']['max_danger_gain'], 3)
        self.assertEqual(all_rows['oracle']['max_danger_loss'], 3)
        stats = all_rows['methods']['rel_hy']
        self.assertEqual((stats['replaced'], stats['changed_groups']), (6, 3))
        self.assertEqual((stats['lost']['danger'], stats['gained']['danger']), (3, 3))
        self.assertEqual(stats['net']['danger'], 0)
        for k, net in enumerate([0, 1, -1, 0]):
            self.assertEqual(panels[f'fold{k}']['methods']['rel_hy']['net']['danger'], net)
        remote = panels['remote']['methods']['rel_hy']
        self.assertEqual((remote['selected']['n'], remote['net']['free'], remote['net']['contact']),
                         (2, -1, 1))
        self.assertEqual(remote, panels['remote_fold3']['methods']['rel_hy'])
        prior['hy'].reverse()
        with self.assertRaisesRegex(ValueError, 'M25 top5 replay hy'):
            rb.report(fit, owners, prior)

    def test_ties_and_label_independence(self):
        fit, owners = fixture()
        fit['rel_hy'] = np.ones(rb.judge.SHAPE)
        prior = rb.judge.report(fit, owners, rb.BASE)['top5_cases']
        normal = rb.locked(fit, owners, prior['rgbd'])
        keys = rb.judge.tie_keys(owners['ids'], 34).reshape(rb.judge.SHAPE)
        expected = sorted(range(2, 8), key=lambda a: keys[1, a])[:2]
        self.assertEqual([a for h, a in normal['cases']['rel_hy'] if h == 10], sorted(expected))
        owners['fixed_block'] = owners['y'] = np.zeros_like(owners['quiet'])
        changed = rb.locked(fit, owners, prior['rgbd'])
        self.assertEqual(normal['cases'], changed['cases'])
        self.assertEqual(changed['panels']['all']['oracle']['no_danger'], 3)
        self.assertEqual(changed['panels']['all']['oracle']['max_danger_gain'], 0)

    def test_oracle_against_exhaustive_assignments(self):
        base = np.array([[1, 0, 1, 0, 1, 1, 0, 0]], bool)
        pools = [(0, np.array(pair)) for pair in [(0, 1), (2, 3), (4, 5), (6, 7)]]
        for state in product(range(3), repeat=4):
            values = np.array([*state, 1, 2, 1, 0])
            bad, free = values == 1, values == 0
            actual = rb.opportunity(base, pools, dict(danger=bad[None], free=free[None]))
            options = [list(combinations(a, int(base[h, a].sum()))) for h, a in pools]
            deltas = [int(bad[[i for group in chosen for i in group]].sum() - bad[base[0]].sum())
                      for chosen in product(*options)]
            self.assertEqual((actual['max_danger_gain'], actual['max_danger_loss']),
                             (max(deltas), -min(deltas)))
            self.assertEqual(actual['no_free'], int(not free[:2].any()) + int(not free[2:4].any()))
            self.assertEqual(actual['max_free_to_danger'], int((free[:4:2] & bad[1:4:2]).sum()))
            self.assertEqual([actual[k] for k in ('movable', 'zero_quota', 'full_quota')], [2, 1, 1])

    def test_dependencies_and_prior_binding(self):
        f, o = fixture()
        with tempfile.TemporaryDirectory() as path:
            root = Path(path)
            fit, owners, prior = (root/k for k in ('fit', 'owners', 'prior'))
            pins = {}

            def write(folder, **meta):
                folder.mkdir(exist_ok=True)
                (folder/'done.json').write_text(json.dumps(dict(data=rb.judge.wide.DATA, **meta)))
                pins[folder] = rb.digest(folder/'done.json')
                (root/'dependencies').write_text(''.join(f"{d}  {p/'done.json'}\n" for p, d in pins.items()))

            def records(folder, arrays):
                folder.mkdir()
                np.savez(folder/'cases.npz', **arrays)
                return {'cases.npz': rb.digest(folder/'cases.npz')}

            write(owners, files=records(owners, o))
            write(prior, owners=pins[owners], **rb.judge.report(f, o, rb.BASE))
            write(fit, files=records(fit, f), owners=pins[owners], prior=pins[prior], methods=rb.METHODS)
            with patch.object(rb.judge, 'OWNERS', pins[owners]):
                rb.main(root, fit, owners, prior)
                self.assertEqual(json.loads((root/'done.json').read_bytes())['prior'], pins[prior])
                with self.assertRaises(FileExistsError):
                    rb.main(root, fit, owners, prior)
                (prior/'done.json').write_text('{}')
                with self.assertRaisesRegex(ValueError, 'reference receipt'):
                    rb.receipts(root, fit, owners, prior)
                write(prior, owners=pins[owners])
                with self.assertRaisesRegex(ValueError, 'M25 prior receipt'):
                    rb.receipts(root, fit, owners, prior)


if __name__ == '__main__':
    unittest.main()

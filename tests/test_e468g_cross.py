import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from experiments.E4_68G_relations import cross as c
from experiments.E4_68G_relations import posterior as post


def fixture():
    p = np.full((3, 2), .5)
    y = np.tile([True, False], (3, 1))
    contact = np.zeros_like(y)
    # Under R=0 the four separate posteriors are .25, .75, .5, .5.
    table = np.full((3, 4, 2, 2, 4), .25)
    table[:, 0] = [[.6, .2, .1, .1], [.2, .6, .1, .1]]
    table[:, 1] = table[:, 0, :, ::-1]
    code = np.zeros((3, 4, 2), int)
    book = dict(code=code, gap=np.zeros_like(code, bool), center=np.zeros_like(code, bool),
                trigger=np.zeros((3, 4), int))
    return p, y, contact, book, table


class TestCross(unittest.TestCase):
    def test_expected_loss_of_random_single_ticket_and_full_trigger_denominator(self):
        p, y, contact, book, table = fixture()
        result, _, observed, zero = c.evaluate(p, y, contact, book, table, {})
        np.testing.assert_array_equal(observed, zero)
        self.assertAlmostEqual(result['uniform']['brier'], (.25**2+.75**2+.5**2*2)/4)
        self.assertGreater(result['uniform']['brier'], ((observed.mean(1)-y)**2).mean())
        self.assertEqual(result['uniform']['missed'], .75)
        self.assertEqual(result['uniform']['false_free'], 2.25)
        self.assertEqual(result['chosen']['rank_counts'], [6, 0, 0, 0])
        self.assertEqual(result['first']['trigger']['n'], 3)
        self.assertEqual(result['first']['others']['n'], 3)
        self.assertEqual(result['trigger_only']['n'], 6)
        self.assertEqual(result['trigger_only']['false_free'], 3)
        self.assertEqual(result['first']['false_free'], 0)
        self.assertAlmostEqual(result['trigger_only']['brier'], (.75**2+.5**2)/2)
        self.assertIsNone(result['first']['strata']['nonzero']['gain'])

    def test_perturbing_replies_changes_no_selection_and_gap_is_not_clearance(self):
        p, y, contact, book, table = fixture()
        assigned = np.broadcast_to(np.arange(4)[None, :, None] == 1, book['code'].shape)
        result, gain, _, _ = c.evaluate(p, y, contact, book, table, {'assigned': assigned})
        book['code'][:, 0, 0] = [1, 2, 3]
        book['gap'][:, 0, 0] = True
        other, again, _, _ = c.evaluate(p, y, contact, book, table, {'assigned': assigned})
        np.testing.assert_array_equal(gain, again)
        self.assertEqual(result['chosen']['rank_counts'], other['chosen']['rank_counts'])
        self.assertEqual(other['chosen']['same_as']['assigned'], 0)
        self.assertNotEqual(result['chosen']['brier'], other['chosen']['brier'])
        self.assertEqual(result['chosen']['zero'], other['chosen']['zero'])
        strata = other['chosen']['strata']
        self.assertEqual(strata['nonzero']['n'], 3)
        self.assertEqual(strata['gap']['n'], 3)
        self.assertEqual(strata['residual_gap']['n'], 1)
        self.assertEqual(strata['r0']['actual_over_zero'], 0.)
        book['center'][1, :, 0] = True
        newer = c.evaluate(p, y, contact, book, table, {})[0]
        self.assertEqual(newer['chosen']['strata']['residual']['n'], 0)

    def test_reject_out_of_range_addresses_and_duplicate_or_missing_instructions(self):
        like = np.full((3, 2, 5, 2, 4), .25)
        for row in ([-1, 1, 2, 3], [0, 1, 2, 5], [0, 1, 2, 2]):
            with self.assertRaisesRegex(ValueError, 'paid addresses'):
                c.paid_tables(like, np.tile(row, (3, 1)))
        p, _, _, book, table = fixture()
        for value in (False, True):
            with self.assertRaisesRegex(ValueError, 'assignment'):
                c.plan(p, table, {'assigned': np.full(book['code'].shape, value)})
        table[0, 0, 0, 1, 0] = 0.
        with self.assertRaisesRegex(ValueError, 'paid likelihood'):
            c.plan(p, table, {})


def mock_run(root, arm, idx, predicted, p, like, y, contact, center, code, gap):
    """Synthetic sealed rows. Scores reconstructed directly by history and ticket."""
    run = root/arm
    run.mkdir()
    tickets, updates, methods = [], [], {}
    n, a = p.shape
    for method in post.METHODS:
        addr = np.arange(4) if method == 'geometry' else np.arange(4)+1+idx
        gains = np.stack([post.expected(p[h], like[h])[:, addr] for h in range(n)])
        choice = gains.argmax(2)
        for h, j, d in np.ndindex(n, 4, a):
            k = addr[j]
            r = code[h, d, k]
            row = dict(method=method, h=h, rank=j+1, d=d, trigger=(j+h) % a, patch=k,
                       expected=gains[h, d, j], use=int(j == choice[h, d]), response=r,
                       hit=r % 2, refute=r//2, gap=int(gap[h, d, k]), center48=int(center[h, d]))
            tickets.append(row)
        methods[method] = {}
        for stage in ('first', 'one_of_four'):
            scores, exp_gain = np.empty_like(p), np.empty_like(p)
            for h, d in np.ndindex(p.shape):
                j = 0 if stage == 'first' else int(choice[h, d])
                row = tickets[-n*4*a+(h*4+j)*a+d]
                l0, l1 = like[h, d, row['patch'], :, row['response']]
                z = p[h, d]
                scores[h, d] = z*l1/((1-z)*l0+z*l1)
                exp_gain[h, d] = row['expected']
                updates.append(dict(**row, stage=stage, prior=z, posterior=scores[h, d]))
            actual = post.outcomes(scores, p, y, contact)
            actual['parents'] = [post.outcomes(*(x[h:h+3] for x in (scores, p, y, contact)))
                                 for h in range(0, n, 3)]
            methods[method][stage] = dict(updates=dict(posterior=actual),
                                           expected_mean=float(exp_gain.mean()),
                                           realized_mean=-actual['brier_change'])
    post.private_csv(run/'tickets.csv', tickets)
    post.private_csv(run/'updates.csv', updates)
    files = {path.name: c.digest(path) for path in run.glob('*.csv')}
    receipt = dict(targets=c.TARGETS, replies=c.REPLIES, predictions=predicted,
                   files=files, methods=methods)
    (run/'done.json').write_text(json.dumps(receipt, allow_nan=False))
    return run


class TestCrossReplay(unittest.TestCase):
    def test_all_pools_and_conditioners_reconstruct_and_reject_tampering(self):
        rng = np.random.default_rng(6827)
        shape = (6, 3, 7)
        p = rng.uniform(.05, .95, shape[:2])
        y = p > .6
        center = p > .8
        contact = np.zeros_like(y)
        contact.ravel()[np.flatnonzero(~y)[:4]] = True
        code = rng.integers(0, 4, shape)
        gap = rng.random(shape) < .4
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            prior, replies, target = (root/(k+'.npz') for k in ('prior', 'replies', 'target'))
            np.savez(prior, risk=p)
            np.savez(replies, center=center)
            np.savez(target, contact=contact)
            files, runs, seals = {}, [], {}
            for i, arm in enumerate(c.ARMS):
                like = rng.dirichlet(np.ones(4), size=(*shape, 2))
                pred = root/(arm+'.npz')
                np.savez(pred, risk=p, like=like)
                files[pred.name] = c.digest(pred)
                run = mock_run(root, arm, i, files[pred.name], p, like, y, contact, center, code, gap)
                runs.append(run)
                seals[arm] = c.digest(run/'done.json')
            meta = root/'done.json'
            meta.write_text(json.dumps(dict(prior=c.digest(prior), files=files)))
            args = target, replies, prior, root, *runs
            # Replace only external pins and the fixed-size F3 label reader. Keep confirm,
            # the G6 joins, posterior calculations and diagonal checks live.
            with patch.object(post, 'SHAPE', shape), patch.dict(c.POST, seals), \
                    patch.object(c, 'PRIOR', c.digest(prior)), patch.object(c, 'LIKE', c.digest(meta)), \
                    patch.object(c, 'read_train', return_value=(y, code, gap)):
                c.main(root/'out', *args)
                with (runs[1]/'tickets.csv').open('a') as fp:
                    fp.write('\n')
                with self.assertRaisesRegex(ValueError, 'purchase digest'):
                    c.main(root/'second', *args)
            done = json.loads((root/'out/done.json').read_text())
            archive = root/'out/cases.npz'
            self.assertEqual(done['files'][archive.name], c.digest(archive))
            self.assertEqual(archive.stat().st_mode & 0o777, 0o600)
            with np.load(archive, allow_pickle=False) as saved:
                for i, pool in enumerate(c.POOLS):
                    for j, arm in enumerate(c.ARMS):
                        cell = done['results'][pool][arm]
                        delta = cell['decomposition']
                        self.assertAlmostEqual(delta['first_to_uniform']['mean'] +
                                               delta['uniform_to_chosen']['mean'],
                                               delta['first_to_chosen']['mean'])
                        loss = (saved['posterior'][i, j]-y[:, None, :])**2
                        self.assertAlmostEqual(cell['uniform']['brier'], loss.mean())
                        self.assertAlmostEqual(cell['first']['brier'], loss[:, 0].mean())
                        rank = saved['chosen_rank'][i, j]
                        chosen = np.take_along_axis(loss, rank[:, None, :]-1, 1)[:, 0]
                        self.assertAlmostEqual(cell['chosen']['brier'], chosen.mean())
                        np.testing.assert_allclose(cell['chosen']['parents']['brier'],
                                                   chosen.reshape(2, -1).mean(1))
                        self.assertAlmostEqual(cell['chosen']['actual_over_zero'],
                                               cell['chosen']['zero']['brier']-chosen.mean())
                        for k in range(3) if i == 0 else [i-1]:
                            key = 'assigned_'+c.ARMS[k] if i == 0 else 'assigned'
                            original = saved['geometry_rank' if i == 0 else 'value_rank'][k]
                            picked = np.take_along_axis(loss, original[:, None, :]-1, 1)
                            self.assertAlmostEqual(cell[key]['brier'], picked.mean())

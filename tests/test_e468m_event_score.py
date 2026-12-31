"""M30 scoring checks with synthetic histories only."""
import json
import unittest

import numpy as np

from experiments.E4_68M_relations import event_score as es


def fixture():
    group = np.repeat(np.arange(50), [3]*38 + [4]*12)
    ids, fold = 10+np.arange(len(group)), group % 4
    fixed = np.zeros((len(ids), 34), bool)
    active = np.zeros_like(fixed)
    contact = np.zeros_like(fixed)
    # An active reversal, a normal contact, then a dual event with static first.
    active[0, 0] = active[1, 2] = contact[1, 0] = True
    fixed[:3, 4] = active[0, 4] = True
    danger = active | fixed
    source = np.where(fixed, 'static', np.where(active, 'active', 'none'))
    interval = np.full((*danger.shape, 2), np.nan)
    interval[fixed] = [.5, .5]
    interval[0, 0] = [.25, .26]
    interval[1, 2] = [.9, 1.]
    base = np.zeros_like(fixed)
    base[0, 0] = base[3, 0] = True
    owner = dict(ids=ids, fold=fold, linked=group < 13, component=group+100,
                 y=danger, contact=contact, fixed_block=fixed, active_block=active,
                 quiet=~base, first_penetration=source, first_penetration_s=interval)
    model = dict(ids=ids, hy=base.astype(np.int8), geometry=np.zeros_like(base))
    action = np.zeros((*danger.shape, 3))
    action[:, 0, 0] = action[:, 2, 0] = 1.
    action[:, 3, 0] = action[:, 4, 0] = -1.
    p = np.zeros((*danger.shape, 7))
    p[..., 0] = 1.
    p[0, 0] = [.6, 0, 0, 0, .1, .3, 0]
    p[1, 0] = [.5, .5, 0, 0, 0, 0, 0]
    p[1, 2] = [.1, 0, 0, .5, 0, 0, .4]
    p[fixed] = [.3, 0, .35, .35, 0, 0, 0]
    train = dict(ids=ids, fold=fold, group=group, action=action, hy=p)
    return train, owner, model, ['hy']


class EventScore(unittest.TestCase):
    def test_closed_bracket_and_half_open_slots(self):
        bracket = np.array([[0., 0.], [.25, .25], [.25, .3], [.4, .5],
                            [.5, .5], [.5, 1.], [1., 1.], [0., 1.], [np.nan, np.nan]])
        source = np.array(['static']*4 + ['active']*4 + ['none'])
        labels = dict(danger=source != 'none', fixed=source == 'static', active=source == 'active')
        mask = es.compatible(source, bracket, labels)
        self.assertEqual([np.flatnonzero(v).tolist() for v in mask],
                         [[1], [1], [1, 2], [2], [5], [5, 6], [6], [4, 5, 6], [0]])
        bracket[-1] = [0., 1.]
        with self.assertRaisesRegex(ValueError, 'bracket'):
            es.compatible(source, bracket, labels)

    def test_joint_loss_source_time_and_contact(self):
        result = es.evaluate(*fixture())
        json.dumps(result, allow_nan=False)
        all_rows = result['panels']['all']
        row = all_rows['all']['methods']['hy']
        self.assertEqual(all_rows['all']['n'], 5508)
        self.assertAlmostEqual(row['joint_logloss'], -np.log(.4*.5*.4*.35**3)/5508)
        self.assertAlmostEqual(row['brier'], (.6**2+.5**2+.1**2+3*.3**2)/5508)
        first = row['first']
        self.assertEqual(first['static']['n'], 3)
        self.assertEqual(first['static']['ties'], 3)
        self.assertEqual(first['static']['joint'], 3)
        # A correct source/time below threshold, then a correct time with the wrong owner.
        self.assertEqual([first['active'][k] for k in ('ambiguous', 'source', 'time', 'joint')],
                         [1, 1, 2, 1])
        self.assertIsNone(result['panels']['remote']['all']['methods']['hy']['first']['all']
                          ['joint_logloss'])
        for key in ('all', 'original', 'expanded'):
            self.assertEqual(sum(result['panels'][f'fold{k}'][key]['n'] for k in range(4)),
                             all_rows[key]['n'])

    def test_union_does_not_hide_losses_or_false_alarms(self):
        result = es.evaluate(*fixture())
        row = result['panels']['all']['original']['methods']['hy']
        self.assertEqual(row['native'], dict(hit=0, miss=1, false_free=0, false_contact=1))
        self.assertEqual(row['protected'], dict(hit=1, miss=0, false_free=1, false_contact=1))
        self.assertEqual(result['original_changes']['hy'],
                         dict(added=dict(danger=[], free=[], contact=[11]),
                              removed=dict(danger=[10], free=[13], contact=[])))
        ranking = result['panels']['all']['ranking']
        self.assertEqual(ranking['original']['methods']['hy'], dict(win=1, tie=0, loss=1))
        self.assertEqual(ranking['alternatives']['hy']['n'], 1)
        self.assertEqual(ranking['crossed']['hy']['n'], 1)
        self.assertEqual(ranking['crossed']['hy']['four'], 0)

    def test_reject_unscorable_predictions_and_inconsistent_alignment(self):
        for vector, error in [([1., 0, 0, 0, 0, 0, 0], 'zero probability'),
                              ([.6, 0, 0, 0, .1, .2, 0], 'invalid probabilities'),
                              ([.6, 0, 0, 0, .1, np.nan, 0], 'invalid probabilities')]:
            args = fixture()
            args[0]['hy'][0, 0] = vector
            with self.assertRaisesRegex(ValueError, error):
                es.evaluate(*args)
        args = fixture()
        args[1]['first_penetration'][0, 0] = 'static'
        with self.assertRaisesRegex(ValueError, 'full path'):
            es.evaluate(*args)
        args = fixture()
        args[2]['ids'] = args[2]['ids'][::-1]
        with self.assertRaisesRegex(ValueError, 'M23 panel'):
            es.evaluate(*args)


if __name__ == '__main__':
    unittest.main()

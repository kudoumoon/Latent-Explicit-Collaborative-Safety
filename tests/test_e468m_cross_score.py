"""M28 scoring with synthetic histories and predictions only."""
import json
import unittest

import numpy as np

from experiments.E4_68M_relations import cross_score as cs


def fixture():
    # 38 triples and 12 quadruples. The first 20 events have reversed orders.
    group = np.repeat(np.arange(50), [3]*38 + [4]*12)
    ids, fold = np.arange(len(group)), group % 4
    y = np.zeros(cs.judge.SHAPE, bool)
    y[:114:3, 0] = True
    y[1:60:3, 2] = True
    y[[114, 118, 122, 123], 0] = True
    y[[126, 130], 2:] = True
    y[134, 2:11] = True
    y[138:140, 2] = True
    contact = np.zeros_like(y)
    contact[1, 0] = True
    hy = np.zeros_like(y)
    hy[:12:3, 0] = True
    owners = dict(ids=ids, fold=fold, linked=group < 13, component=group+100, y=y,
                  fixed_block=np.zeros_like(y), active_block=y, contact=contact, quiet=~hy)
    model = dict(ids=ids, hy=hy, geometry=np.zeros_like(y), hy_risk=hy*.6, geometry_risk=y*0.)
    action = np.zeros((*y.shape, 3))
    action[..., 0] = np.arange(34) - 1
    action[:, 0, 0] = 3
    fit = dict(ids=ids, group=group, fold=fold, action=action, length=np.linalg.norm(action, axis=-1))
    for task in cs.ev.TARGETS:
        for arm in cs.ev.METHODS:
            fit[task+'_'+arm] = y*.7
    learn = dict(ids=ids, fold=fold, **{key: y*0. for key in cs.METHODS})
    learn['active_cross_hy'] = y*.8
    ref = cs.order.report(fit, owners, model, cs.ev.report(fit, owners, model))
    return learn, fit, owners, model, cs.METHODS, json.loads(json.dumps(ref))


class CrossScore(unittest.TestCase):
    def test_replay_all_panels_and_strict_intersection(self):
        report = cs.evaluate(*fixture())
        all_rows = report['panels']['all']['methods']
        self.assertEqual(len(all_rows), 52)
        good = all_rows['active_cross_hy']
        self.assertEqual((good['win'], good['original_win'], good['joint']['four']), (349, 86, 20))
        self.assertEqual(good['joint']['components'], list(range(100, 120)))
        self.assertEqual(good['budget']['hit'], 4)
        self.assertEqual(len(report['selected_ids']['active_cross_hy']), 4)
        self.assertEqual(report['risk']['active_cross_hy'][0], [.8, 0., 0., .8])
        tied = all_rows['any_cross_hy']
        self.assertEqual((tied['tie'], tied['original_tie'], tied['joint']['four']), (349, 86, 0))
        remote = report['panels']['remote']['methods']['active_cross_hy']
        self.assertEqual(remote['joint']['accepted'], list(range(13, 20)))
        self.assertEqual(remote['joint']['events'], list(range(13, 20)))

    def test_reject_changed_controls_and_incomplete_predictions(self):
        args = fixture()
        args[-1]['panels']['fold0']['rows']['active_rel_hy']['win'] += 1
        with self.assertRaisesRegex(ValueError, 'M27 replay'):
            cs.evaluate(*args)
        args[0]['active_cross_hy'][1, 1] = np.nan
        with self.assertRaisesRegex(ValueError, 'raw score'):
            cs.evaluate(*args)
        args[0]['ids'] = args[0]['ids'][::-1]
        with self.assertRaisesRegex(ValueError, 'M28 ids'):
            cs.evaluate(*args)

    def test_contact_allowed_and_fixed_elsewhere_excluded(self):
        action = np.zeros((3, 6, 3))
        action[:, :, 0] = [1, 0, 1, -1, -1, -2]
        active, fixed, contact = (np.zeros((3, 6), bool) for _ in range(3))
        active[0, 2] = fixed[2, 4] = contact[0, 3] = True
        labels = dict(active=active, fixed=fixed, free=~(fixed | active | contact), contact=contact)
        pairs = cs.alternatives(np.zeros(3), labels, action, np.linalg.norm(action, axis=-1))
        self.assertEqual(np.column_stack(pairs).tolist(), [[0, 2, 3]])

    def test_four_requires_both_directions(self):
        q = np.array([[0, 1, 0, 1]])
        score = np.array([[1., 3.], [0., 4.]])
        self.assertEqual(cs.order.joint(score, q)['both'], 1)
        stats = cs.intersection(cs.matrix(score, q), q, np.array([True]), np.zeros(2), np.zeros(2))
        self.assertEqual(stats['four'], 0)


if __name__ == '__main__':
    unittest.main()

import json
import unittest

from experiments.E4_67C8G_memory.metrics import METHODS, _tables, _validate, _mirrors, summarize


def entry(kept=0, outcome=False, first=False, logit=0.):
    return dict(kept=kept, live=kept, pool=int(first or outcome), first=first, hit=outcome,
                logit=logit, fixed=None if logit is None else logit-1.,
                reads=0 if logit is None else 2)


def row(i, g, a, n, joint, geo, label='BLOCK'):
    methods = {m: entry(n, bool(n), bool(n)) for m in METHODS}
    methods.update(joint=joint, geo=geo)
    return dict(i=i, g=g, a=a, label=label, n=n, early=n, slots=3, old_alarm=False,
                methods=methods)


class Scores(unittest.TestCase):
    def setUp(self):
        self.rows = [row('a', 'secret1', 6, 2, entry(1, True, False, 1.), entry(logit=None)),
                     row('a', 'secret1', 20, 0, entry(), entry(), 'FREE'),
                     row('a', 'secret1', 2, 0, entry(), entry()),
                     row('b', 'secret2', 4, 1, entry(), entry(1, False, True))]

    def test_votes_groups_and_retention_losses(self):
        data = _tables(self.rows, list(_mirrors(_validate(self.rows))))
        self.assertNotIn('secret', json.dumps(data, allow_nan=False))
        block = data['methods']['joint']['block']
        self.assertEqual((block['n'], block['supported'], block['kept']), (3, 2, 1))
        self.assertEqual((block['mass'], block['macro_kept']), (.25, .25))
        self.assertEqual(block['gained_at_review'], 1)
        self.assertEqual(data['methods']['geo']['block']['first_lost'], 1)
        self.assertEqual(data['methods']['joint']['vs_full']['causes']['kept'], 1)
        p = data['joint_vs']['geo']['kept']
        self.assertEqual((p['gain'], p['loss'], p['delta'], p['leave']), (1, 1, -.25, [-1., .5]))
        self.assertEqual(data['joint_vs']['geo']['mass']['n'], 2)

    def test_missing_is_not_a_negative_prediction(self):
        methods = _tables(self.rows, list(_mirrors(_validate(self.rows))))['methods']
        g = methods['geo']['risk']['all']['logit']
        self.assertEqual((g['readable'], g['BLOCK']['missing'], g['BLOCK']['quiet']), (3, 1, 0))
        self.assertEqual(g['brier'], .25)
        self.assertEqual(methods['joint']['risk']['common']['logit']['n'], 3)
        self.assertEqual(methods['joint']['mirror']['all']['logit']['wins'], 1.)
        self.assertIsNone(methods['joint']['mirror']['common']['logit']['macro'])
        self.assertEqual(methods['joint']['risk']['all']['fixed']['BLOCK']['alarm'], 1)

    def test_reject_invalid(self):
        with self.assertRaises(ValueError):
            summarize(self.rows)
        with self.assertRaises(ValueError):
            _validate(self.rows+[self.rows[0]])
        self.rows[0]['methods']['joint']['pool'] = 0
        with self.assertRaises(ValueError):
            _validate(self.rows)

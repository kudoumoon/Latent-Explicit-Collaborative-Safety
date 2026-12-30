"""Frozen G9 normalization identities on artificial masses."""
import unittest

import numpy as np

from experiments.E4_68G_relations import surface_local as local


class Local(unittest.TestCase):
    def test_initial_weight_not_a_free_gain(self):
        first = np.array([1., 2., .1])
        second = np.array([3., 1., .1])
        rest = np.array([10., 1., 2.])
        full, paid = local.shifts(first/(first+rest), second/(second+rest))
        np.testing.assert_allclose(full, np.log((second+rest)/(first+rest)))
        np.testing.assert_allclose(paid, np.log(second/first))
        self.assertTrue((np.abs(paid) >= np.abs(full)).all())

    def test_never_rescue_zero_support(self):
        for x in (0., 1., -1., np.nan):
            with self.assertRaises(ValueError):
                local.shifts(np.array([x]), np.array([.01]))

    def test_center_paired_and_reflection(self):
        risk = np.array([[.5, .2]])
        mass = np.array([[.3, .01]])
        def response(next_mass):
            measured = local.sigmoid(local.logit(risk)+local.shifts(mass, next_mass)[0])
            return dict(risk=risk, q0=mass, q1=next_mass, measured=measured)
        rows = local.predict(response(mass*2), response(mass*.5))
        for key in ('local', 'global'):
            a, b, c, d = (local.logit(rows[f'{key}_{i}']) for i in local.CONTROLS)
            np.testing.assert_allclose(b-c, a-b)
            np.testing.assert_allclose(d-b, (a-b).mean())
        with self.assertRaises(ValueError):
            local.predict(response(mass), dict(response(mass), risk=risk+.1))

    def test_legal_actions_included_in_no_hint(self):
        held = dict(y=np.array([1, 0, 0, 1], bool), contact=np.array([0, 0, 1, 0], bool),
                    center=np.array([0, 0, 1, 0], bool), hit=np.array([1, 0, 1, 0], bool),
                    residual=np.array([0, 0, 0, 1], bool))
        x = local.conditional(held)
        values = np.array([.2, .85, .7, .4])
        rec = local.subset(values, values, held, x['no_hint'])
        self.assertEqual([rec[k] for k in ('n', 'missed', 'false_free', 'contact')], [2, 1, 1, 0])
        self.assertEqual(int(x['new_block'].sum()), 1)
        self.assertEqual(int(x['new_free'].sum()), 0)
        self.assertEqual(int(x['new_contact'].sum()), 0)

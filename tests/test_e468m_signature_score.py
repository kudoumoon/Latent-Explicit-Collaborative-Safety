import unittest
from unittest.mock import patch

import numpy as np

from experiments.E4_68M_relations import signature_score as ss


class TestSignatureScore(unittest.TestCase):
    def test_only_positive_mass_is_a_request(self):
        q = np.array([[[0.,0.,0.,0.,0.], [0.,.6,.6,0.,0.], [.4,.4,.4,.4,.4]]])
        result = ss.nominations(q)
        np.testing.assert_array_equal(result['picks'][0],
                                      [[-1,-1,-1,-1],[1,2,-1,-1],[0,1,2,3]])
        np.testing.assert_array_equal(result['top_count'], [[0,2,5]])
        np.testing.assert_array_equal(result['boundary_tie'], [[False,False,True]])
        mask = np.zeros_like(q, bool)
        mask[..., -1] = True
        np.testing.assert_array_equal(ss.first_hit(mask, result['picks']), [[0,0,0]])
        mask[0,1,2] = True
        self.assertEqual(ss.first_hit(mask, result['picks'])[0,1], 2)

    def test_fourth_tie_not_a_boundary_unless_some_sites_excluded(self):
        result = ss.nominations(np.array([[[1.,.8,.5,.5,.1], [1.,.8,.5,.5,.5]]]))
        np.testing.assert_array_equal(result['fourth_count'], [[2,3]])
        np.testing.assert_array_equal(result['boundary_tie'], [[False,True]])

    def test_invalid_support_is_not_silently_clipped(self):
        for value in (-.01,1.001,np.nan,np.inf):
            with self.subTest(value=value), self.assertRaises(ValueError):
                ss.nominations(np.full((1,1,4), value))

    def test_distinct_synchronous_and_certified_hits(self):
        panel = dict(code=np.array([[2,0], [0,2], [0,0]]), contact=np.zeros((3,2),bool),
                     aux=np.full((3,2,5), -1), local=np.full((3,2,5), -1))
        panel['aux'][0,0,1] = panel['aux'][1,1,4] = 1
        panel['local'][0,0,3] = panel['local'][1,1,4] = 1
        panel['local'][2,0,3] = 0
        pairs = {key:np.empty((0,4),int) for key in ('release','alt','same','reverse')}
        pairs['swap'] = np.array([[0,0,1,0],[0,0,2,0],[1,1,2,1]])
        q = np.zeros((3,2,5))
        q[0,0,[1,3]] = [.4,.9]
        fields = ss.evidence(panel, pairs, q)
        self.assertEqual(fields['rank'][0,0], 2)
        self.assertEqual(fields['physical_rank'][0,0], 1)
        np.testing.assert_array_equal(fields['contrast_rank'], [0,1,0])
        # A repeated endpoint is counted for each sibling. The empty row stays in the panel.
        risk = np.array([[.5,.2],[.6,.7],[.1,.2]])
        values = ss.measurements(panel, pairs, risk, fields)
        np.testing.assert_array_equal(values['swap_hit4'][1], [True,True,False])
        np.testing.assert_array_equal(values['swap_physical_joint4'][1], [False,True,False])
        np.testing.assert_array_equal(values['swap_zero'][1], [False,False,True])
        np.testing.assert_array_equal(values['hit4'][1], [True,False])
        self.assertEqual(int(values['swap_contrast_joint4'][1].sum()), 1)
        conditional = ss.conditional(values)
        self.assertEqual(conditional['sync']['available'], 2)
        self.assertEqual(conditional['sync']['nominated'], 1)
        self.assertEqual(conditional['physical']['joint_rate'], 1.)
        empty = ss.evidence(panel, pairs, np.zeros_like(q))
        values = ss.measurements(panel, pairs, risk, empty)
        self.assertIsNone(ss.conditional(values)['sync']['hit_rate'])

    def test_state_and_frozen_floor(self):
        row = dict(fixed=np.zeros((3,1)), active=np.full((3,1), .5), risk=np.full((3,1), .75),
                   state=np.full((3,1,4),.25), fixed_law_risk=np.full((3,1),.5),
                   support=np.zeros((3,1,4)))
        ss.validate(row)
        for key in ('fixed_law_risk','active','risk','state'):
            with self.subTest(key=key), self.assertRaises(ValueError):
                ss.validate({**row, key:np.zeros_like(row[key])})

    def test_changes_keep_both_directions_and_component_signs(self):
        comp = np.array([0,1,2])
        def stats(hits):
            row = dict(swap_hit4=(np.arange(3),np.asarray(hits,bool)))
            return row, ss.cs.component_sums(row, comp)
        new, current = stats([1,0,1])
        old, previous = stats([0,1,1])
        diff, _ = ss.ms.paired(new, old, current, previous, comp)
        self.assertEqual(diff['swap_hit4']['gain'], 1)
        self.assertEqual(diff['swap_hit4']['loss'], 1)
        np.testing.assert_allclose(diff['swap_hit4']['leave_one'], [-.5,.5])

    def test_summary_works_with_no_nominations_or_legal_movement(self):
        panel = dict(code=np.array([[2],[0],[0]]), contact=np.zeros((3,1),bool),
                     component=np.zeros(3,int), aux=np.full((3,1,4),-1),
                     local=np.full((3,1,4),-1))
        panel['aux'][0,0,3] = 1
        pairs = {key:np.empty((0,4),int) for key in ('release','alt','same','reverse')}
        pairs['swap'] = np.array([[0,0,1,0],[0,0,2,0]])
        def predictions(folder, meta, arm, frozen):
            v = np.zeros((3,1))
            for seed in ss.SEEDS:
                frozen['fixed',seed] = v
            yield 'mean', dict(risk=v, active=v, fixed_law_risk=v,
                               peak=v, support=np.zeros((3,1,4)))
        with patch.object(ss, 'inputs', return_value=('pin',{},panel,pairs)), \
                patch.object(ss, 'predictions', predictions), patch.object(ss, 'seal') as seal, \
                patch.object(ss.wide_score, 'save_private', return_value={}), \
                patch('builtins.print'):
            ss.main(None, None, None, None, None)
        result = seal.call_args.kwargs
        self.assertEqual(result['methods']['signature']['mean']['micro']['swap_zero'], 2)
        self.assertEqual(result['fixed_law']['normal']['mean']['micro']['swap_hit4'], 0)
        self.assertEqual(result['paired']['pure']['mean']['swap_both']['gain'], 0)

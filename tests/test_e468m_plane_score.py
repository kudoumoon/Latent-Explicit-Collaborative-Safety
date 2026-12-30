import unittest
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

import numpy as np

from experiments.E4_68M_relations import plane_score as ps


class PlaneScore(unittest.TestCase):
    def test_signed_motion_and_missing_coverage(self):
        active = np.array([[True, True, False], [True, False, False]])
        valid = np.array([[True, False, True], [True, True, True]])
        panel = dict(masks_active=active, normal_truth=np.array([[.5, -.5], [1., .5], [0., 0.]]))
        delta = np.zeros((2, 2, 3))
        delta[0, :, 0] = [-.5, -.25]
        delta[1, :, 0] = [0., 1.]
        values = ps.motion_values(panel, valid, delta)
        np.testing.assert_array_equal(values['normal_missing'][1], [False, True, False])
        np.testing.assert_array_equal(values['normal24_mae_m'][0], [0, 1])
        np.testing.assert_allclose(values['normal24_mae_m'][1], [1., 0.])
        np.testing.assert_allclose(values['normal36_mae_m'][1], [.25, 1.])

    def test_motion_checks_and_address_units(self):
        valid = np.array([[True, True, True]])
        panel = dict(masks_active=valid, normal_reference=np.zeros((1, 2, 3)), normal_valid=valid)
        row = dict(delta=np.zeros((1, 2, 3), np.float32), valid=valid,
                   choice=np.array([[[0, -1, 1], [0, 1, 2]]], np.int16))
        with patch.object(np, 'load', side_effect=lambda p: nullcontext(row)):
            _, choice, _ = ps.motion(None, 'centre', panel)
            count = ps.address_counts(choice, valid)
            self.assertEqual(count['24'], dict(n=3, same=1, moved=1, missing=1))
            self.assertEqual(count['36']['same'], 3)
            row['delta'][0, 0, 1] = .1
            with self.assertRaisesRegex(ValueError, 'centre normal'):
                ps.motion(None, 'centre', panel)
            row['choice'][0, 1, 0] = -2
            with self.assertRaisesRegex(ValueError, 'motion fields'):
                ps.motion(None, 'geometry', panel)

    def test_probabilities_and_displacements_averaged_before_scoring(self):
        # Each three-history event reuses one hazardous endpoint twice.
        active = np.zeros((6, 4), bool)
        active[:, 0] = True
        panel = dict(component=np.repeat([1, 3], 3), code=np.tile([[2], [0], [0]], (2, 1)),
                     masks_active=active, normal_truth=np.zeros((6, 2)),
                     contact=np.zeros((6, 1), bool), aux=np.full((6, 1, 4), -1),
                     local=np.full((6, 1, 4), -1))
        panel['aux'][::3, 0, 1] = 1
        panel['local'][:, 0, 0] = (panel['code'][:, 0] > 0).astype(int)
        pairs = {k: np.empty((0, 4), int) for k in ('release', 'same', 'reverse', 'alt')}
        pairs['swap'] = np.array([[0, 0, 1, 0], [0, 0, 2, 0], [3, 0, 4, 0], [3, 0, 5, 0]])

        def predictions(folder, meta, arm, frozen):
            risks, support = [], np.zeros((6, 1, 4))
            support[:, 0, 0] = .5
            for seed, p in zip(ps.ms.SEEDS, [.25, .25, 1.]):
                risk = np.zeros((6, 1))
                if arm == 'hy':
                    risk[::3] = p
                risks.append(risk)
                yield str(seed), dict(risk=risk, fixed_law_risk=risk, support=support)
            risk = np.mean(risks, axis=0)
            yield 'mean', dict(risk=risk, fixed_law_risk=risk, support=support)

        def motion(path, arm, panel):
            value = {6801: -.5, 6802: 0., 6803: .5}[int(path.stem.split('_')[-1])]
            return np.full((6, 2, 4), value), np.full((6, 2, 4), 2), np.ones_like(active)

        with patch.object(ps, 'inputs', return_value=('pin', {}, panel, pairs)), \
                patch.object(ps.ss, 'predictions', predictions), patch.object(ps, 'motion', motion), \
                patch.object(ps.wide_score, 'save_private', return_value={}) as save, \
                patch.object(ps, 'seal') as seal, patch('builtins.print'):
            ps.main(None, Path('model'), None, None, None, None)
        result = seal.call_args.kwargs
        hy = result['methods']['hy']
        self.assertEqual(hy['mean']['micro']['normal24_mae_m'], 0.)
        self.assertEqual(hy['6801']['micro']['normal24_mae_m'], .5)
        self.assertEqual(hy['mean']['micro']['swap_contrast_joint4'], 4)
        self.assertEqual(hy['mean']['micro']['joint4'], 0)
        self.assertEqual(hy['mean']['swap_success']['endpoints'], 2)
        self.assertEqual(hy['mean']['leave_one']['swap_both'], [1., 1.])
        self.assertEqual(result['paired']['rgb']['mean']['active_miss']['gain'], 2)
        self.assertEqual(result['fixed_law']['geometry']['mean']['micro']['active_miss'], 2)
        self.assertIn('hy_6801_choice', save.call_args.args[-1])
        self.assertNotIn('hy_mean_choice', save.call_args.args[-1])

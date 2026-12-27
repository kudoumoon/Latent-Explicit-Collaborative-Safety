import unittest
import numpy as np
from experiments.E4_67C11_value import interpolation_run as runner, interpolation_score as score
from experiments.E4_67C11_value.background_score import summary


class TransferTest(unittest.TestCase):
    def test_visibility_is_required(self):
        a = np.array([[1, 0, 0], [1, 0, 1], [0, 1, 0], [1, 0, 0]], dtype=bool)
        visible = np.ones_like(a)
        visible[-1, 1] = False
        r = score.direction(np.ones(4, bool), visible, a)
        for k in ('missing', 'only_positive', 'only_reverse', 'multiple'):
            self.assertEqual(r[k].sum(), 1)
        self.assertEqual(r['only_stationary'].sum(), 0)
        with self.assertRaises(ValueError):
            score.direction(np.zeros(4, bool), visible, a)

    def test_times_and_donor(self):
        methods = ['fixed', 'prior', 'rgb_1051', 'rgb_2027', 'Z_1051', 'Z_2027',
                   *runner.HEADS, 'warp', 'mean', 'patch', 'mask', 'raw', 'median']
        score_grid = np.zeros((90, 12, 1560), dtype=np.uint8)
        score_grid[np.arange(90), :, np.arange(90)] = 1
        donors = np.stack([np.roll(np.arange(90), i) for i in (1, -1)])
        res = runner.nominate({k: score_grid for k in methods}, donors)
        x, y = res['H_1051']
        np.testing.assert_array_equal(x-y, np.full_like(y, 3*1560))
        np.testing.assert_array_equal(x, res['H_1051_early2'][0])
        np.testing.assert_array_equal(y[donors[1]], res['H_1051_early2'][1])
        np.testing.assert_array_equal(x[donors[0]], res['H_1051_both1'][0])

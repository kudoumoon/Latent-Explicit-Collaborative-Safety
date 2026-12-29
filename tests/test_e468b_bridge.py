import unittest

import numpy as np

from experiments.E4_68B_value.bridge import signals


class Queues(unittest.TestCase):
    def test_risk_repeats_and_future_reads_only_short(self):
        data = {'future': np.zeros((336, 3, 9, 3))}
        for k in ('neutral', 'refute'):
            data[k+'_event'] = np.zeros((336, 3, 10))
            for field in ('q', 'source'):
                data[k+'_'+field] = np.ones((336, 3, 10, 9))
        data['future'][:, 1:] = 9.
        x = signals({'m': ('split', data)})
        np.testing.assert_allclose(x['m']['value'], .5)
        np.testing.assert_allclose(x['riskm']['value'][:, :, 0], 2/3)
        np.testing.assert_allclose(x['riskm']['value'][:, :, 1], .75)

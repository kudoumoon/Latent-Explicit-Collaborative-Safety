import unittest
import numpy as np
from experiments.E4_67C24_reader.serve import single
from experiments.E4_67C24_reader.model import Reader


class Single(unittest.TestCase):
    def test_hypothetical_read(self):
        pilot = Reader(2, 8, 3).double().eval()
        x = dict(h=np.ones((1, 5, 2, 8)), index=np.arange(5)[None, None],
                 geo=np.zeros((1, 1, 5, 3)), moves=np.ones((1, 1, 2)),
                 segment=np.ones((1, 1, 5, 4)), mask=np.ones((1, 1, 5), bool))
        result = single(pilot, x, np.arange(5), 'v11')
        self.assertTrue(0 < result['risk'] < 1)
        self.assertEqual(len({i['id'] for i in result['sites_if_previous_miss']}), 4)
        self.assertNotIn('decision', result)

import unittest

from wms.history_address import address


class HistoryAddress(unittest.TestCase):
    def test_edges(self):
        self.assertEqual(address([0, 1, 4, 5, 8, 9, 12], 4799).tolist(),
                         [[i, 29, 51] for i in (0, 1, 1, 2, 2, 3, 3)])
        self.assertEqual(address(0, 0).tolist(), [0, 0, 0])
        for t, p in [(-1, 0), (13, 0), (1, -1), (1, 4800), (0., 2)]:
            with self.assertRaises(ValueError):
                address(t, p)

import unittest
import numpy as np

from wms.smb_batch import family, permission, sensor_only


class Batch(unittest.TestCase):
    def test_scopes(self):
        self.assertEqual(permission('F3-13', 'f3_train'), 'F3')
        for case in ('A001', 'A100', 'B07'):
            permission(case, 'diagnostic')
            with self.assertRaises(PermissionError):
                permission(case, 'f3_train')
        with self.assertRaises(PermissionError):
            permission('F3-13', 'independent_test')
        for bad in ('A000', 'A01', 'F3-14', 'B08'):
            with self.assertRaises(KeyError):
                family(bad)

    def test_no_truth_or_action_bank(self):
        data = {k: np.zeros(n) for k, n in [('rgb', 1), ('command_m', 3),
                                           ('depth_m', 1), ('request_cv', 1)]}
        with self.assertRaises(ValueError):
            sensor_only(data)
        for v in data.values():
            v.setflags(write=False)
        sensor_only(data)
        for k in ('label', 'history', 'floor', 'actions_m'):
            with self.assertRaises(ValueError):
                sensor_only(dict(data, **{k: data['rgb']}))

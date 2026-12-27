"""Synthetic A4 tests. No benchmark access."""
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from experiments.E4_67C11_value import aux_replay as a
from experiments.E4_67C11_value.audit_score import facts
from experiments.E4_67C11_value.intake import fingerprint
from wms.smb import paths


UP = [0., -1., 0.]


def fixture(dy=0.):
    d = np.zeros((2, 480, 832), np.float32)
    d[0, 244, 421], d[1, 244, 421] = .6, 2.
    command = np.array([0., dy, .8])
    return dict(K_rgb=np.array([[450., 0., 421.], [0., 450., 244.], [0., 0., 1.]]),
                camera_cv=np.tile(np.eye(4), (2, 1, 1)), t_s=np.arange(2)/24,
                depth_m=d, valid=d > 0, query_index=np.array(1),
                request_index=np.arange(3), request_cv=paths(command[None], 3), command_m=command)


def pair():
    row = dict(split='dev', protocol='main', actions=1, trial='one', group='H0001',
               scene='s', dimensions=[480, 832], sha='a', filename='x.npz',
               calibration=dict(mode='unidentified', up=None))
    axis = dict(index=120, input_sha='a', prior='unidentified', up=UP, reason=None,
                source='H', mode='source_pose', relative_pose_error=0., metadata_sha='m'*64,
                max_height_m=0.)
    return row, axis


class Auxiliary(unittest.TestCase):
    def test_parent_link_and_ue(self):
        row, axis = pair()
        a.match(120, row, axis)
        for update in [dict(index=0), dict(input_sha='b'), dict(source='U'),
                       dict(up=[0, 1, 1]), dict(mode='unsupported')]:
            with self.subTest(update=update), self.assertRaises(ValueError):
                a.match(120, row, dict(axis, **update))
        row.update(group='U0001', calibration=dict(mode='cv_registered', up=UP))
        axis.update(source='U', prior='cv_registered', mode='registered_ue')
        a.match(120, row, axis)
        with self.assertRaisesRegex(ValueError, 'registration'):
            a.match(120, row, dict(axis, up=[0., 1., 0.]))

    def test_seal_rejects_tampering(self):
        row, axis = pair()
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            x = fixture()
            np.savez(root/'x.npz', **x)
            row.update(sha=a.digest(root/'x.npz'), arrays=fingerprint(x))
            axis.update(input_sha=row['sha'])
            record = a.run_one(root, root, row, axis)
            (root/'exit').write_text('0')
            meta = dict(scope=a.SCOPE, parents=a.PARENTS, rows=1, index=a.dump(root/'private.json', [record]))
            pin = a.dump(root/'done.json', meta)
            args = root, pin, {120: row}, [axis]
            (sealed,) = a.sealed_rows(*args)
            self.assertNotIn('trial', sealed)
            self.assertNotIn('y', sealed)
            with self.assertRaisesRegex(ValueError, 'digest'):
                a.sealed_rows(root, 'wrong', {120: row}, [axis])
            (root/record['name']).write_text('{}')
            with self.assertRaisesRegex(ValueError, 'digest'):
                a.sealed_rows(*args)

    def test_na_is_neither_recovery_nor_unknown(self):
        row, axis = pair()
        old, _ = a.measure(fixture(), None)
        new, _ = a.measure(fixture(), UP)
        (issued,) = facts(row, old, old, [dict(status='BLOCK')])
        data = dict(index=120, axis=axis, raw=new)
        result = a.join(row, data, old, ['v3'], issued)
        panel = a.panel([result])
        metrics = panel['labels']['BLOCK']
        self.assertEqual(metrics['original_to_aux']['v3']['pairs'], {'NA>UNKNOWN': 1})
        self.assertEqual(metrics['original_to_aux']['v3']['scenes'], 0)
        self.assertEqual(metrics['original_coverage']['applicable'], 0)
        self.assertEqual(metrics['coverage']['applicable'], 1)
        self.assertEqual((result['last'], result['v3'], result['any_old']),
                         ('UNKNOWN', 'UNKNOWN', 'REJECT'))
        self.assertEqual(issued['v3'], 'NA')
        json.dumps(panel, sort_keys=True, allow_nan=False)
        with self.assertRaisesRegex(ValueError, 'issued'):
            a.join(row, data, old, [], dict(issued, v3='UNKNOWN'))
        changed, _ = a.measure(fixture(.01), UP)
        na = a.join(row, dict(data, raw=changed), old, [], issued)
        self.assertTrue(all(na[k] == 'NA' for k in a.METHODS))
        self.assertFalse(na['coverage']['applicable'])

    def test_ue_conflict_and_plan_sensitivity(self):
        old, _ = a.measure(fixture(), UP)
        new = deepcopy(old)
        new['v3_log']['state'] = 'different'
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            data = dict(index=120, raw=new, axis=dict(mode='source_pose'))
            self.assertEqual(a.differences(out, [data], [old]), [['v3_log']])
            data['axis']['mode'] = 'registered_ue'
            with self.assertRaisesRegex(ValueError, 'UE'):
                a.differences(out, [data], [old])
            self.assertTrue((out/'conflicts.json').exists())

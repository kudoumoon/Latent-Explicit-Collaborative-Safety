import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from wms import smb_frozen as frozen


class FrozenDevelopmentTest(unittest.TestCase):
    def setUp(self):
        tree = tempfile.TemporaryDirectory()
        self.addCleanup(tree.cleanup)
        self.root = Path(tree.name)
        (self.root/'tables').mkdir()
        ledger = self.root/'tables/paper_access.csv'
        ledger.write_text(
            'trial,id,unit,split,source,paper_candidate,excluded,paper_use,use,family\n'
            'a,A,scene,dev,HSSD,1,,main_dev,main,F6\n'
            'b,B,scene,dev,HSSD,1,,uncertainty_only,controlled,F1\n'
            'c,B,scene,dev,HSSD,1,,reveal,controlled,F1\n'
            'd,D,scene,dev,HSSD,0,,main_dev,main,F1\n'
            'e,E,scene,dev,HSSD,1,,matched_contact,controlled,F2\n'
            'f,F,scene,dev,HSSD,1,bad,main_dev,main,F1\n'
            'g,G,scene,test,HSSD,1,,main_test,main,F1\n'
            'h,H,scene,train,HSSD,1,,main_train,main,F3\n', encoding='utf-8-sig')
        pin = patch.object(frozen, '_LEDGER', hashlib.sha256(ledger.read_bytes()).hexdigest())
        pin.start()
        self.addCleanup(pin.stop)
        self.rows = frozen.catalog(self.root, 'dev')

    def test_scope_and_integrity(self):
        self.assertEqual([(r['trial'], r['protocol']) for r in self.rows],
                         [('a', 'main'), ('b', 'f1_control'), ('c', 'f1_control')])
        self.assertEqual([r['trial'] for r in frozen.catalog(self.root, 'train')], ['h'])
        with self.assertRaises(ValueError):
            frozen.catalog(self.root, 'test')
        with patch.object(frozen, '_read') as reader:
            for key, value in [('split', 'train'), ('trial', 'g'), ('queue', 'reveal')]:
                with self.assertRaises(ValueError):
                    frozen.load(self.root, dict(self.rows[0], **{key: value}), depth=True)
            reader.assert_not_called()
        (self.root/'tables/paper_access.csv').write_bytes(b'changed')
        with self.assertRaises(ValueError):
            frozen.catalog(self.root, 'train')

    def test_control_cut_and_whitelist(self):
        x = {k: np.zeros(1) for k in frozen._BASE}
        x.update(rgb=np.zeros((25, 1, 1, 3), np.uint8), command_m=np.zeros(3))
        with patch.object(frozen, '_read', return_value=x):
            self.assertIs(frozen.load(self.root, self.rows[1], depth=False), x)
            with self.assertRaisesRegex(ValueError, 'prefix'):
                frozen.load(self.root, self.rows[2], depth=False)
        for name in ('depth_m', 'label', 'trial', 'actions_m'):
            with patch.object(frozen, '_read', return_value=dict(x, **{name: np.zeros(1)})):
                with self.assertRaisesRegex(ValueError, 'boundary'):
                    frozen.load(self.root, self.rows[1], depth=False)

    def test_observation_hashes(self):
        fields = {'rgb': 'rgb', 'command': 'actions_m', 'pose': 'camera_cv', 'clock': 't_s',
                  'intrinsics': 'K_rgb', 'd': 'depth_m', 'uv': 'depth_uv'}
        x = {k: np.arange(6, dtype=np.float64) for k in fields.values()}
        file = self.root/'tables/decode.csv'
        sums = [hashlib.sha256(x[k].tobytes()).hexdigest() for k in fields.values()]
        file.write_text('trial,'+','.join(fields)+'\na,'+','.join(sums)+'\n')
        with patch.object(frozen, '_DECODE', hashlib.sha256(file.read_bytes()).hexdigest()):
            frozen._check_main(self.root, 'a', x)
            x['depth_m'][0] = 1.0
            with self.assertRaisesRegex(ValueError, 'differs'):
                frozen._check_main(self.root, 'a', x)

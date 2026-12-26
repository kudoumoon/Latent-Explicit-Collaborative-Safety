"""Tiny synthetic NPZs exercise the strict dynamic adapter without server access."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from wms import smb_diverse as provider


class DiverseReaderTests(unittest.TestCase):
    def setUp(self):
        work = TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.d = self.root/'dynamic'
        self.g = self.d/'data/F1_demo'
        self.g.mkdir(parents=True)
        rgb = np.zeros((2, 4, 6, 3), dtype=np.uint8)
        depth = np.ones(rgb.shape[:3], dtype=np.float32)
        depth[1, 0, 0] = 0
        np.savez(self.g/'A.npz', rgb=rgb, camera_cv=np.stack([np.eye(4)]*2),
                 t_s=np.array([0., .125]), K_rgb=np.eye(3), depth_m=depth,
                 truth=np.array([1]), untrusted=np.array([{}], dtype=object))
        self.bank = np.arange(102, dtype=np.float64).reshape(34, 3)
        self.bank[1] = 0
        np.save(self.g/'actions.npy', self.bank)
        catalog = self.d/'diverse/catalog'
        catalog.mkdir(parents=True)
        (catalog/'strict_trials.csv').write_text(
            'trial,split\nexample,train\nreserved,external\n', encoding='utf-8-sig')
        self.eligibility = catalog/'eligibility.csv'
        self.eligibility.write_text(
            'id,source,scene,split,family,new,strict,training_candidate\n'
            'F1_demo,HSSD,HSSD/example,train,F1,0,1,1\n')
        private = self.d/'collection/private'
        private.mkdir(parents=True)
        (private/'requests.json').write_text(json.dumps({
            'example': dict(folder='F1_demo', arm='A')}))
        (private.parent/'raw_hashes.csv').write_text(
            'group,relative,sha256\n'+''.join(
                f'F1_demo,data/F1_demo/{p.name},{self.digest(p)}\n' for p in self.g.iterdir()))
        self.pins = {str(p.relative_to(self.d)): self.digest(p)
                     for p in self.d.rglob('*') if p.is_file() and p.parent != self.g}
        for mock in [patch.object(provider, 'PINS', self.pins),
                     patch.object(provider, 'SIZES', {'train': (1, 1)})]:
            mock.start()
            self.addCleanup(mock.stop)

    @staticmethod
    def digest(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    def test_public_fields_and_native_order(self):
        row, = provider.catalog(self.root, 'train')
        self.assertEqual(row, dict(trial='example', split='train', protocol='diverse',
                                   group='F1_demo', family='F1', scene='HSSD/example'))
        rgb = provider.load(self.root, row, depth=False)
        full = provider.load(self.root, row, depth=True)
        self.assertEqual(set(rgb), {'camera_cv', 'K_rgb', 'rgb', 't_s', 'actions_m'})
        self.assertEqual(set(full), set(rgb) | {'depth_m', 'valid'})
        self.assertEqual(full['depth_m'].dtype, np.float32)
        np.testing.assert_array_equal(full['valid'], full['depth_m'] > 0)
        for k in rgb:
            np.testing.assert_array_equal(full[k], rgb[k])
        order = [0, 1, 33, 3, 17, 13, 11, 5, 2, 8, 26, 28, 10, 21, 4, 25, 9,
                 18, 32, 14, 27, 19, 22, 30, 29, 23, 6, 24, 16, 31, 7, 15, 20, 12]
        np.testing.assert_array_equal(rgb['actions_m'], self.bank[order])

    def test_no_reserved_split_or_substituted_route(self):
        for split in ('test', 'external', 'challenge', ''):
            with self.assertRaisesRegex(ValueError, 'split'):
                provider.catalog(self.root, split)
        row, = provider.catalog(self.root, 'train')
        row['group'] = '../another'
        with self.assertRaisesRegex(ValueError, 'route'):
            provider.load(self.root, row, depth=True)
        clean, = provider.catalog(self.root, 'train')
        self.assertEqual(clean['group'], 'F1_demo')

    def test_digests_rechecked_after_index_creation(self):
        row, = provider.catalog(self.root, 'train')
        (self.g/'A.npz').write_bytes(b'bad payload')
        with self.assertRaisesRegex(ValueError, 'digest'):
            provider.load(self.root, row, depth=False)
        self.eligibility.write_text('invalid')
        with self.assertRaisesRegex(ValueError, 'digest'):
            provider.catalog(self.root, 'train')

    def test_training_candidate_flag_is_mandatory(self):
        self.eligibility.write_text(self.eligibility.read_text().replace(',0,1,1', ',0,1,0'))
        self.pins['diverse/catalog/eligibility.csv'] = self.digest(self.eligibility)
        with self.assertRaisesRegex(ValueError, 'training scope'):
            provider.catalog(self.root, 'train')

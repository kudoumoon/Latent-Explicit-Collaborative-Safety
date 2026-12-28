import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from experiments.E4_67C16_value import controlled as c


def fixture():
    pose = np.eye(4)
    pose[:3] = [[1, 0, 0, 0], [0, 0, 1, -.3], [0, -1, 0, 1]]
    old, new = 7*26+13, 7*26+12
    cam = dict(camera_cv=np.tile(pose, (13, 1, 1)), K_rgb=c.K, t_s=np.arange(13)/24,
               rgb=np.zeros((13, 480, 832, 3), dtype=np.uint8))
    obs = dict(old=np.full((480, 832), 3.), dep=np.full((13, 60, 80), 3.),
               axes=np.array([[0., 1.], [1., 0.]]), loc=np.array([old, old+4]))
    obs['old'][224:256, 416:448] = .9
    cam['rgb'][4, 224:256, 416:448] = 130
    cam['rgb'][8, 224:256, 384:416] = 130
    row = dict(query=[[dict(decision='PASS', gap=g) for _ in range(3)] for g in (.6, .1)],
               simple=[dict(wide=.6), dict(wide=.1)], loc=obs['loc'].tolist())
    tokens = np.zeros((2, 30, 52, 3))
    tokens[0, 14:16, 26:28] = 1
    tokens[1, 14:16, 24:26] = 1
    return old, new, cam, obs, row, tokens


class ControlledTest(unittest.TestCase):
    def test_history_to_moved_tile_read_then_decide(self):
        old, new, cam, obs, row, tokens = fixture()
        item = c.plan(row, cam, obs, tokens, tokens)
        picks = dict(zip(c.METHODS, item['picks'], strict=True))
        self.assertEqual(picks['geometry'], old)
        for name in ('rgb', 'Z', 'H', 'rgb_H'):
            self.assertEqual(picks[name], new)
        self.assertNotEqual(picks['shift_H'], new)
        with tempfile.TemporaryDirectory() as folder, patch.object(c, 'N', 1):
            panel = Path(folder)
            new_image = np.full((480, 832), 3.)
            new_image[224:256, 384:416] = .9
            np.savez(panel/'new000.npz', fresh=new_image)
            np.savez(panel/'poison.npz', truth=np.zeros(1))
            (panel/'exit').write_text('0\n')
            manifest = panel/'manifest.sha256'
            manifest.write_text(''.join(f'{c.digest(f)}  {f.name}\n' for f in panel.iterdir()))
            runs = {'panel': ('.', c.digest(manifest))}
            with patch.dict(c.RUNS, runs):
                archive = c.Archive(panel, 'panel')
                a = {key: np.array([value]) for key, value in item.items()}
                pin = c.seal(panel/'addresses.npz', a)
                sealed = c._npz(panel/'addresses.npz', pin, a)
                output = c.reread(archive, sealed)
                self.assertTrue((output['verdict'][0, 0] == 'PASS').all())
                j = c.METHODS.index('H')
                self.assertEqual(output['verdict'][0, j, 0].tolist(), ['PASS', 'REJECT', 'REJECT'])
                self.assertTrue((output['verdict'][0, :, 1] == 'PASS').all())
                with self.assertRaises(FileExistsError):
                    c.seal(panel/'addresses.npz', a)
                with self.assertRaises(ValueError):
                    archive.numeric('poison.npz', ('fresh',))
                (panel/'new000.npz').write_bytes(b'corrupt')
                with self.assertRaises(ValueError):
                    c.reread(archive, sealed)

    def test_low_points_override_visual_only_in_scope(self):
        old, new, cam, obs, row, tokens = fixture()
        obs['dep'][8, 30, 40] = .9
        obs['dep'][9:, 30, 39] = .9
        item = c.plan(row, cam, obs, tokens, tokens)
        self.assertEqual(item['coarse'][0, 4].tolist(), [0, 1, 1])
        self.assertEqual(item['coarse'][1, 3].tolist(), [0, 1, 1])
        picks = dict(zip(c.METHODS, item['picks'], strict=True))
        self.assertEqual(picks['recent'], new)
        self.assertEqual(picks['H'], old)
        row['query'][0][1]['decision'] = 'REJECT'
        row['query'][0][2]['decision'] = 'UNKNOWN'
        picked = c.plan(row, cam, obs, tokens, tokens)['picks']
        self.assertEqual(picked[c.METHODS.index('H')], new)

    def test_degenerate_and_unregistered(self):
        old, _, cam, obs, row, tokens = fixture()
        ids = c.slate(old)
        picks = c.select(ids, np.zeros((5, 9, 3), int), np.ones(3, bool), np.zeros((3, 9)))
        self.assertTrue((picks == old).all())
        with self.assertRaises(ValueError):
            c.slate(26)
        cam['camera_cv'][8, 1, 3] += .001
        with self.assertRaises(ValueError):
            c.plan(row, cam, obs, tokens, tokens)

    def test_temporal_and_outcome_accounting(self):
        base = np.array([['PASS', 'UNKNOWN', 'REJECT'], ['PASS']*3])
        truth = np.array([[['PENETRATION', 'FREE', 'CONTACT'], ['CONTACT']*3]])
        left = c.decide(base, 0, np.array([[1, 0, 0]]))
        right = c.decide(base, 1, np.array([[0, 1, 0]]))
        self.assertEqual(left[0, 0].tolist(), ['REJECT', 'UNKNOWN', 'REJECT'])
        table = c.counts(truth, base[None], left)
        self.assertEqual((table['fixed'], table['normal_pass'], table['unknown']), (1, 3, 1))
        result = c.paired(truth, left, right, np.array([5]))
        self.assertEqual([result[k] for k in ('fixed', 'lost', 'normal_gained', 'normal_lost')],
                         [1, 0, 1, 0])
        self.assertEqual(result['by_family'], [0, 1, 0, 0, 0, 0])

from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from experiments.E4_14_material import compare, material, panel, scene


class ClothTests(unittest.TestCase):
    def test_matching(self):
        a = np.eye(2)
        self.assertIsNone(compare.margin(a, a*0))
        self.assertIsNone(compare.margin(a+1-a, a+1-a))
        self.assertEqual(compare.margin(a, a), 1.)
        self.assertEqual(compare.margin(a, a[::-1]), -1.)
        with self.assertRaises(ValueError):
            compare.margin(a, a*np.nan)
        features = compare.descriptors(np.random.default_rng(853).normal(size=(13, 2, 32, 36)))
        p = dict.fromkeys(('b27', 'b33', 'vit', 'vae'), a)
        g = dict.fromkeys(p, a*0)
        r = compare.compare(features, features, False, (p, p, g, g))
        self.assertEqual(r['scores']['joint'], 1.)
        self.assertEqual(r['scores']['wrong_history'], .5)
        self.assertEqual(compare.predict(['CONTACT']*2, r['choices'])['joint'], 'CONTACT')
        self.assertEqual(compare.predict(['FREE', 'PENETRATION'], r['choices'])['no_history'], 'UNKNOWN')

    def test_observed_windows(self):
        meta = scene.generate(852, '0000')
        data = {}
        for phase in (0, 1):
            samples, hashes = material.geometry(meta, phase)
            self.assertEqual(len(hashes), 13)
            for name in ('AB', 'AA'):
                clip, coverage = material.observe_clip(852, phase, samples, name)
                self.assertEqual(panel.mirrored(clip['rgb'], samples), name == 'AA')
                self.assertEqual(clip['rgb'].shape, (13, 480, 832, 3))
                np.testing.assert_allclose(clip['weights'].sum((1, 2))*256, coverage[-1])
                data[phase, name] = compare.descriptors(material.rectify(clip, samples))
        votes = compare.compare(data[0, 'AB'], data[1, 'AB'], False)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'private').mkdir()
            actions = StringIO()
            panel.history(root, meta, [], votes, scene.paths(), StringIO(), actions)
            rows = [json.loads(s) for s in actions.getvalue().splitlines()]
            self.assertEqual(len(rows), 4)
            for row in rows:
                self.assertEqual(row['truth'], row['decisions'][0])
                self.assertLessEqual(np.linalg.norm(np.diff(row['path'], axis=0), axis=1).sum(), 6.)

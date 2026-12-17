import json
import unittest

import numpy as np

from experiments.E4_09_recheck import mechanism as m, run, scene


class TestRecheck(unittest.TestCase):
    def test_motion_evidence(self):
        f = np.zeros(13, dtype=[('n','<u2'), ('distance','<f8')])
        self.assertIsNone(m.track(f)['speed'])
        self.assertEqual(m.track(f)['model'], 0)
        f['n'][:4] = 3
        f['distance'][:4] = 1.45 - .10*np.arange(4)
        self.assertAlmostEqual(m.track(f)['speed'], .5)
        self.assertEqual(m.track(f)['model'], 1)
        f['distance'][:4] = .75
        self.assertEqual(m.track(f)['model'], 0)

    def test_ties(self):
        self.assertEqual(run.rank([None, 3]), 'unknown')
        self.assertEqual(run.rank([1, 1]), 'tie')
        self.assertEqual(run.rank([0, 1]), 'far')

    def test_source(self):
        meta = scene.generate(117, 'single_minus')
        frames = scene.render(meta)
        s, _ = m.write(frames)
        features, costs = m.build_index(frames)
        self.assertEqual(costs['index_bytes'], 520)
        pred, _ = m.predict(s, features, scene.paths()['minus'])
        json.dumps([pred, features.tolist()], allow_nan=False)
        p = pred['centers'][0]
        src = pred['sources'][0]
        self.assertEqual(run.evidence(frames, meta['solids'], p, src)['status'], 'stale')
        self.assertEqual(run.evidence(frames, meta['solids'], p, None)['status'], 'missing')
        with self.assertRaisesRegex(ValueError, 'source pixel'):
            run.evidence(frames, meta['solids'], p, dict(src, pixel=-1))

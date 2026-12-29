import json
import unittest

import numpy as np

from experiments.E4_08_retrieval import run, scene
from experiments.E4_08_retrieval.index import choose, ITEM, MISSING


class TestRetrieval(unittest.TestCase):
    def test_no_observation(self):
        a = np.zeros((13,80,1), dtype=ITEM)
        a['row'] = MISSING
        path = scene.paths()['L0']
        self.assertIsNone(choose(a, 1, path))
        a[3, 1, 0] = [-.43,.1,1.], 4
        a[8, 4, 0] = [-.43,.1,1.], 4
        self.assertEqual(choose(a, 1, path)['tick'], 3)

    def test_nonpanel_fixture(self):
        frames = scene.render(scene.generate(117, 'both'))
        args = run.build(frames)
        path = scene.paths()['R1']
        path.setflags(write=False)
        result, times = run.plan(*args[:-1], path)
        trail, hits, n = run.evaluate(frames, path, result)
        self.assertEqual(hits['all'], n>0)
        self.assertEqual(len(trail), 13)
        self.assertTrue(all(not b or hits['all'] for b in hits.values()))
        json.dumps([result, times, args[-1], hits, trail], allow_nan=False)

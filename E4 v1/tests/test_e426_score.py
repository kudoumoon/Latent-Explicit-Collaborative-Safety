import unittest

import numpy as np

from experiments.E4_26_remap.score import check_camera, decide, describe


class ScoreTest(unittest.TestCase):
    def test_exact_camera(self):
        w = dict(s=1, d=44, code=[0, 18, 9, 27],
                 view=[[.17578125, 0, 0], [.17578125, 0, .419921875], [.17578125, 0, 0], [0, 0, 0]])
        check_camera(w, 'write')
        with self.assertRaises(ValueError):
            check_camera(dict(w, s=-1), 'write')

    def test_rule(self):
        draw = np.random.default_rng(3).integers(0, 12, size=(100, 12))
        x = np.ones((12, 2, 2, 2))
        old = describe(x, draw)
        x[:, :, 1] = -1
        flip = describe(x, draw)
        raw = dict(zip(('27', '33'), (flip, flip)))
        self.assertEqual(decide(flip, raw)['joint'], 'flip')
        self.assertEqual(decide(flip, dict(raw, **{'33': old}))['joint'], 'unresolved')
        self.assertEqual(decide(old, {'27': old, '33': old})['joint'], 'old_or_last')
        x[:, 0, 1, 0] = 0.
        result = decide(describe(x, draw), raw)
        self.assertEqual(result, dict(I='unresolved', P='flip', joint='unresolved'))

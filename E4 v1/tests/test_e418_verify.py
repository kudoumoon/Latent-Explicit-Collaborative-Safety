import unittest

import numpy as np

from experiments.E4_18_denoise import verify, score


class TestVerify(unittest.TestCase):
    def test_euler(self):
        x = np.array([1., -1., 0., 1.], dtype=np.float32)
        velocity = np.array([0., 0., -2., 2.], dtype=np.float32)
        a = np.array([1., -1., 1.25, -.25], dtype=np.float32)
        b = np.array([0x3f80, 0xbf80, 0x3fa0, 0xbe80], dtype=np.uint16)
        self.assertEqual(verify.native_step(x, velocity),
                         (verify.digest(a.tobytes()), verify.digest(b.tobytes())))

    def test_rounding(self):
        x = np.array([1+1/256, 1+3/256, -1-1/256, -1-3/256], dtype=np.float32)
        b = np.array([0x3f80, 0x3f82, 0xbf80, 0xbf82], dtype=np.uint16)
        self.assertEqual(verify.native_step(x, x*0.)[1], verify.digest(b.tobytes()))

    def test_anchor(self):
        state = 'a'*64
        entry = dict(i=3, t=625., input=state, before=state, after=state, velocity=state, integrated=state)
        verify.transition([entry], 'left', {}, state)
        with self.assertRaises(ValueError):
            verify.transition([entry], 'left', {}, 'b'*64)

    def test_within_layout(self):
        def measure(x):
            return dict(layouts={str(s): dict(interaction=s+x) for s in score.SEEDS})
        self.assertEqual(score.paired(measure(3), measure(1))['ci95'], [2., 2.])

    def test_velocity_sign(self):
        class Fixture:
            def __getitem__(self, key):
                present = key[1] in ('L', 'B') if len(key) == 4 else bool(key[2])
                return np.full((1, 4, 1, 1), float(present), dtype=np.float32)
        data = Fixture()
        self.assertEqual(score.project(data, data, .625)[0]['match'], -.625)
        self.assertEqual(score.project(data, data, -1.)[0]['match'], 1.)

"""Synthetic arrays only. No rendering or access to experiment inputs."""
from hashlib import sha256
from pathlib import Path
import tempfile
import unittest

import numpy as np

from experiments.E4_05_portability import audit


class PortabilityTests(unittest.TestCase):
    def test_field_identity(self):
        x = np.array([0, 255], dtype=np.uint8)
        result = audit.compare_field(x, x[::-1])
        self.assertEqual((result['changed'], result['max_abs']), (2, 255.))
        self.assertFalse(audit.compare_field(x, x.astype(float))['exact'])
        self.assertFalse(audit.compare_field(0., -0.)['exact'])
        self.assertIsNone(audit.compare_field(x, x[:, None])['changed'])
        with self.assertRaises(ValueError):
            audit.compare_field(np.nan, 0.)

    def test_lossless_and_integrity(self):
        frames = [dict(rgb=np.ones((2, 4, 3), dtype=np.uint8)[:, ::2],
                       valid=np.ones((2, 2), dtype=bool), depth=np.full((2, 2), float(t)),
                       K=np.eye(3), camera_to_world=np.eye(4)) for t in range(14)]
        pitch = np.arange(14, dtype=float)

        def fingerprint(frame):
            return sha256(b''.join(frame[k].tobytes() for k in audit.FIELDS)).hexdigest()

        meta = dict(frames=list(map(fingerprint, frames)), pitch=pitch.tolist())
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'sample.npz'
            audit.pack(path, frames, pitch)
            h = sha256(path.read_bytes()).hexdigest()
            decoded, angles = audit.unpack(path, h)
            audit.verify(meta, decoded, angles, fingerprint)
            angles[1] = np.nextafter(angles[1], 2.)
            with self.assertRaisesRegex(ValueError, 'pitch'):
                audit.verify(meta, decoded, angles, fingerprint)
            with self.assertRaisesRegex(ValueError, 'frame hash'):
                audit.verify(meta, decoded[::-1], pitch, fingerprint)
            with self.assertRaises(FileExistsError):
                audit.pack(path, frames, pitch)
            with path.open('ab') as f:
                f.write(b'changed')
            with self.assertRaisesRegex(ValueError, 'transfer hash'):
                audit.unpack(path, h)

    def test_pixel_and_label_are_distinct(self):
        expected = dict(gap=.05, state='FREE', tick=0, pixel=[1, 2])
        changed = audit.difference(expected, dict(expected, tick=1, pixel=[2, 1]))
        self.assertTrue(changed['pixel_changed'] and changed['tick_changed'])
        self.assertFalse(changed['state_changed'])
        self.assertEqual(changed['abs_diff'], 0.)
        with self.assertRaises(ValueError):
            audit.difference(expected, dict(expected, gap=np.inf))

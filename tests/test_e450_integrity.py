from copy import deepcopy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from experiments.E4_29_increment.run import digest
from experiments.E4_50_write_order.integrity import binding, endpoint_record, native_bytes
from scripts.write_jobs import key


class Integrity(unittest.TestCase):
    def test_native_bytes(self):
        x = np.array([0., -0., 1., -1.], np.float32)
        self.assertEqual(native_bytes(x), np.array([0, 32768, 16256, 49024], np.uint16).tobytes())
        for bad in (x+.01, x.astype(float), np.array([np.inf], np.float32)):
            with self.assertRaises(ValueError):
                native_bytes(bad)

    def test_history_alias(self):
        fields = dict(seed=41501, world="O", side="left", n=0, arm="history", alias=None,
                      noise="same", text="text", code=[1], view_x=[0.], offset=8,
                      measured="earlier", noise_seed=4)
        alt = dict(fields, n=1, alias=0)
        records = {key(r): ("a", r) for r in (fields, alt)}
        self.assertIs(endpoint_record(records, key(alt))[1], fields)
        alt["view_x"] = [1.]
        with self.assertRaises(ValueError):
            endpoint_record(records, key(alt))

    def test_terminal_mismatch_and_rgb_digest(self):
        with tempfile.TemporaryDirectory() as p:
            root = Path(p)
            name = "x.npy"
            video = np.arange(18, dtype=np.float32).reshape((2, 3, 3))/20
            np.save(root/name, video)
            row = dict(seed=41501, world="O", side="left", n=0, arm="joint", alias=None)
            sources = {key(row): (p, dict(row, saved={"final": {"native": "N"}}))}
            entry = dict(row, last_z="N", file=name, rgb=digest(video),
                         file_sha256=digest((root/name).read_bytes()))
            first = dict(inputs=[["run_A", "seal"]], rows=[entry])
            with patch("experiments.E4_30_decode.score.SHAPE", video.shape):
                binding(first, first["inputs"], sources, root)
                with self.assertRaisesRegex(ValueError, "seals"):
                    binding(first, [["run_B", "seal"]], sources, root)
                for field in ("last_z", "rgb", "file_sha256"):
                    changed = deepcopy(first)
                    changed["rows"][0][field] = "wrong"
                    with self.assertRaises(ValueError):
                        binding(changed, first["inputs"], sources, root)

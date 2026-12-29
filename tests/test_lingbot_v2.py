from hashlib import sha1, sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from scripts.check_lingbot_v2 import forecast, manifest, verify_file, verify_weights


class LingBotTest(unittest.TestCase):
    def test_reference_shapes(self):
        sample = forecast(2894, 5145, 269, 361)
        self.assertEqual((sample["height"], sample["width"], sample["effective_frames"]),
                         (464, 832, 269))
        self.assertFalse(sample["input_output_aligned"])
        self.assertEqual(forecast(480, 832, 361, 361)["effective_frames"], 349)
        mini = forecast(480, 832, 269, 45)
        self.assertTrue(mini["input_output_aligned"])
        self.assertEqual(mini["chunks"], 3)
        # As in upstream, sqrt(480*832*(480/832)) is slightly below 480.
        self.assertEqual(mini["height"], 464)
        self.assertEqual(mini["self_kv_bytes_per_rank"], 4*30*1536*18*1508)
        self.assertEqual((sample["latents"], sample["chunks"]), (68, 17))
        self.assertEqual(forecast(480, 832, 269, 45, 3)["chunks"], 4)
        with self.assertRaises(ValueError):
            forecast(480, 832, 269, 45, gpus=8)

    def test_shared_asset_precedence(self):
        with TemporaryDirectory() as d:
            (Path(d)/"Wan2.1_VAE.pth").touch()
            with self.assertRaisesRegex(ValueError, "shadow"):
                verify_weights(Path(d), manifest())

    def test_assets_and_integrity(self):
        info = manifest()
        self.assertEqual(sum(f["bytes"] for s in info["sources"]
                             for f in s["files"].values()), 18729186304)
        with TemporaryDirectory() as d:
            p = Path(d)/"file"
            p.write_bytes(b"abc")
            self.assertEqual(verify_file(p, dict(bytes=3, sha256=sha256(b"abc").hexdigest())), 3)
            spec = dict(bytes=3, git_blob=sha1(b"blob 3\x00abc").hexdigest())
            self.assertEqual(verify_file(p, spec), 3)
            p.write_bytes(b"abd")
            with self.assertRaises(ValueError):
                verify_file(p, spec)


if __name__ == "__main__":
    unittest.main()

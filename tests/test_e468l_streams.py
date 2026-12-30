"""Synthetic protocol tests. No server access or benchmark samples."""
import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from wms import smb_batch_streams as streams


def observation():
    depth = np.array([[0, 1]], dtype=np.float32)
    return dict(rgb=np.zeros((1, 2, 3), dtype=np.uint8), depth_m=depth,
                valid=depth > 0, K_rgb=np.eye(3))


class NativeStreamTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enter_temp_directory())
        self.sample = "P2V2-998"
        self.row = dict(frames="2", parent="fake", source="test")
        self.source = Mock()
        self.raw = observation()
        self.source.next.return_value = self.raw
        roster = patch.object(streams, "_p2_roster", return_value={self.sample: self.row})
        factory = patch.object(streams, "_native_source", return_value=self.source)
        self.addCleanup(roster.stop)
        self.addCleanup(factory.stop)
        roster.start()
        self.open_source = factory.start()

    def enter_temp_directory(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        return directory.name

    def stream(self, sample="P2V2-998", split="development"):
        return streams.NativeStream(self.root, sample, split=split)

    def test_unauthorized_requests_fail_before_open(self):
        for split in ("train", "holdout", "test", "independent_test"):
            with self.assertRaises(PermissionError):
                self.stream(split=split)
        for sample in ("P2V2-997", "../998", "998", 998):
            with self.assertRaises(PermissionError):
                self.stream(sample=sample)
        self.open_source.assert_not_called()

    def test_future_replay_and_end_fail_before_io(self):
        stream = self.stream()
        for index in (True, False, 0.0, -1, 1, 2):
            with self.assertRaises(ValueError):
                stream.next(index)
        self.source.next.assert_not_called()
        value = stream.next(0)
        self.assertEqual(set(value), {"rgb", "depth_m", "valid", "K_rgb"})
        for key, array in value.items():
            self.assertFalse(array.flags.writeable)
            self.assertFalse(np.shares_memory(array, self.raw[key]))
        with self.assertRaises(ValueError):
            stream.next(0)
        stream.next(1)
        with self.assertRaises(ValueError):
            stream.next(2)
        self.assertEqual(self.source.next.call_count, 2)

    def test_extra_channels_and_invalid_depth_rejected(self):
        for extra in ("future_rgb", "state", "event", "camera_cv", "request_cv"):
            with self.assertRaises(ValueError):
                streams._observation(dict(self.raw, **{extra: np.eye(4)}))
        for bad in (float("nan"), float("inf"), -1, 1):
            with self.assertRaises(ValueError):
                streams._observation(dict(self.raw, depth_m=np.array([[bad, 1]], np.float32)))

    def test_original_transport_digest_required(self):
        packet = io.BytesIO()
        np.savez(packet, **self.raw)
        digest = hashlib.sha256(packet.getvalue()).hexdigest()
        pins = b"test  controlled/sensor/998.json\n"
        for expected in (digest, "mismatch"):
            receipt = json.dumps(dict(j=998, packet=expected)).encode()
            with patch.object(streams, "_pinned", side_effect=[pins, receipt]):
                if expected == digest:
                    row, = streams._first_frames(self.root)
                    self.assertEqual(row["packet_sha256"], digest)
                    self.assertEqual(row["observed_index"], 0)
                    self.assertTrue(self.raw.keys().isdisjoint(row))
                else:
                    with self.assertRaisesRegex(ValueError, "receipt mismatch"):
                        list(streams._first_frames(self.root))


class RegistryTests(unittest.TestCase):
    def test_p1_never_allows_model_or_scoring_payload_access(self):
        with patch.object(streams, "_pinned") as read:
            for purpose in ("train", "development", "independent_test", "sensor", "score"):
                with self.assertRaises(PermissionError):
                    streams.p1_registry(Path("."), purpose=purpose)
            read.assert_not_called()

    def test_discontinuous_braking_window(self):
        cell = dict(label="BLOCK", native="2", window="[0,1,4]", verified_pairs="[1,2,4]")
        timeline = dict(state="BLOCK", native="2", window=cell["window"],
                        reachable="[0,1,2,4]", issued="[0,1,3,4]")
        self.assertTrue(streams._braking_cell(dict(cell, confirm="1"), dict(timeline, confirm="1")))
        for tick in ("2", "4"):
            with self.assertRaisesRegex(ValueError, "outside"):
                streams._braking_cell(dict(cell, confirm=tick), dict(timeline, confirm=tick))
        with self.assertRaisesRegex(ValueError, "mismatch"):
            streams._braking_cell(dict(cell, confirm="1"), dict(timeline, confirm="1", issued="[1]"))

    def test_pins_and_exclusive_private_files(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            path = root / "record"
            with streams._private(path) as target:
                target.write("evidence")
            self.assertEqual(path.stat().st_mode & 0o777, 0o600)
            with self.assertRaises(FileExistsError):
                streams._private(path)
            with self.assertRaisesRegex(ValueError, "changed"):
                streams._pinned(root, path.name, "stale")
            (root / "redirect").symlink_to(path)
            with self.assertRaisesRegex(ValueError, "link"):
                streams._pinned(root, "redirect", hashlib.sha256(b"evidence").hexdigest())


if __name__ == "__main__":
    unittest.main()

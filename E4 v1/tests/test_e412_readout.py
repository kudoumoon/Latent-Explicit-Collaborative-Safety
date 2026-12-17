import unittest
import numpy as np

from experiments.E4_12_extent import readout, scene
from experiments.E4_12_extent.audit import ceiling, occupied


class ExtentReadout(unittest.TestCase):
    def test_upper_bound_is_coordinatewise_after_json_roundtrip(self):
        box = [[.12, -.84, 0., 1.30, -.72, 1.40]]
        self.assertEqual(occupied(box, [.15, .75, 1.05]), 0)
        self.assertEqual(occupied(box, [.15, -.75, 1.05]), 1)
        self.assertEqual(occupied(box, [.15, -.75, 1.41]), 0)

    def test_controlled_measurements(self):
        data = [{'value': 1.18}, {'value': 1.38}]
        self.assertEqual(readout.estimate(data, True)['prediction'], 'CONTACT')
        for calibrated in (True, False):
            self.assertEqual(readout.estimate([None, data[1]], calibrated)['prediction'], 'UNKNOWN')

    def test_frame_groups(self):
        rows = [dict(seed=1, world=i, cid='same', truth=bool(i & 1 and i & 2)) for i in range(4)]
        histories = {(1, i): dict(hashes=(i & 1, i & 2)) for i in range(4)}
        self.assertEqual(ceiling(rows, histories, (0,))['correct'], 3)
        self.assertEqual(ceiling(rows, histories, (0, 1))['correct'], 4)

    def test_reversible_query(self):
        frames = scene.render(scene.generate(912, '0011'))
        snap, _ = readout.write(frames)
        idx, _ = readout.index(frames)
        old = snap.digest()
        for p in scene.paths().values():
            result, _ = readout.read(snap, idx, p)
            self.assertTrue(all(np.isfinite(a['value']) for a in result['measurements']))
        self.assertEqual(old, snap.digest())

from hashlib import sha256
import json
from pathlib import Path
import unittest

from experiments.E4_27_binding.resume import SEEDS, split_prefix
from experiments.E4_29_increment.run import LEDGERS


class TestPrefix(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        name, pin = LEDGERS[0]
        raw = (Path(__file__).resolve().parents[1]/'E4 v1/outputs'/name/'events.jsonl').read_bytes()
        if sha256(raw).hexdigest() != pin:
            raise ValueError('reference hash')
        cls.ref = list(map(json.loads, raw.splitlines()))

    def test_whole_layouts_only(self):
        for n in range(1, 12):
            stop = 87+20*(n-1)
            for extra in (0, 1, 19):
                rows = self.ref[:stop+extra]
                self.assertEqual(split_prefix(rows, self.ref), (51, stop, list(SEEDS[:n])))

    def test_corrupt_or_unusable_prefix(self):
        for n in (0, 51, 86, 307, 308):
            with self.assertRaises(ValueError):
                split_prefix(self.ref[:n], self.ref)
        for i in (0, 25, 51, 86, 87, 94):
            rows = self.ref[:95]
            rows[i] = dict(rows[i], seed=-1)
            with self.assertRaises(ValueError):
                split_prefix(rows, self.ref)

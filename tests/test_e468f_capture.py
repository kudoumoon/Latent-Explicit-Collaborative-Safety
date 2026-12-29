import json
import tempfile
import unittest
from pathlib import Path
from experiments.E4_68F_relations.capture import manifest, sha


class Admission(unittest.TestCase):
    def test_closed_numeric_roster(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            p = root/'index.json'
            p.write_text(json.dumps({f'{i:03d}': 'f'*64 for i in range(39)}))
            self.assertEqual(len(manifest(root, sha(p), 0, 39)), 39)
            for pin, n in [(sha(p), 38), ('0'*64, 39)]:
                with self.assertRaises((ValueError, RuntimeError, AssertionError)):
                    manifest(root, pin, 0, n)

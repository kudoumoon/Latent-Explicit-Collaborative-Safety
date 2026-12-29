"""C8-D keeps top addresses in per-history files."""
import tempfile
import unittest
from pathlib import Path

from experiments.E4_67C8E_components.run import read_predictions, sha


class ReplayFiles(unittest.TestCase):
    def test_episode_and_pin(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            p = root/'a.json'
            p.write_text('{"logits": {}, "top": {}}')
            old = {'a.json': sha(p)}
            self.assertIn('top', read_predictions(root, old, ['a'])['a'])
            p.write_text('{"logits": {}}')
            for pin in (old, {'a.json': sha(p)}):
                with self.assertRaises(ValueError):
                    read_predictions(root, pin, ['a'])

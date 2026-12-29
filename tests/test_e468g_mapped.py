import tempfile
import unittest
from pathlib import Path
import torch
from experiments.E4_68G_relations.mapped import same_fold, f


class FoldIsolation(unittest.TestCase):
    def test_correct_hash_wrong_fold(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)/'hy_0.pt'
            train, test = f.fold_ids(1)
            torch.save(dict(train=train.tolist(), test=test.tolist()), p)
            with self.assertRaisesRegex(ValueError, 'crossed folds'):
                same_fold(Path(d), {'files': {p.name: f.sha(p)}}, 'hy', 0, 'cpu')

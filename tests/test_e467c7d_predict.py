import unittest

import numpy as np
import torch

from experiments.E4_67C7D_support.predict import (
    USE, close, contrasts, design, differences, evaluate, objective, scores,
    target, training_pairs)


class TestRelations(unittest.TestCase):
    def test_same_ray_and_exclusion(self):
        bins = np.zeros((34, 3, 8), dtype=np.int16)
        bins[6, :, 0] = 5
        bins[20, 0, 0] = 10
        bins[20, 1, 1] = 7
        y = np.zeros((34, 3), bool)
        y[6, [0, 2]], y[20, 1] = True, True
        a, b, x, v, delta, varies = list(contrasts(bins, y))[0]
        self.assertEqual((a, b), (6, 20))
        self.assertEqual(x.tolist(), [True, False, False])
        self.assertEqual(v.tolist(), [False, True, False])
        self.assertEqual(varies.tolist(), [False, True, False])
        close(delta[0], 0)
        close(delta[1, :2], [1, -1])
        close(differences(bins, 20, 6)[1], -delta)

    def test_training_equivalence(self):
        rng = np.random.default_rng(4674)
        d = rng.integers(0, 8, (34, 20, 8))
        d[1] = 0
        counts = np.zeros((34, 20))
        counts[6, 3] = 2
        counts[20, 7] = 4
        labels = np.array(['FREE']*34, dtype='U5')
        labels[[6, 20, 23]] = 'BLOCK'
        row = dict(H=rng.normal(size=(20, 3)), G=rng.normal(size=(20, 4)),
                   cmd=rng.normal(size=(34, 4)), d=d, y=dict(count=counts, labels=labels))
        ix = design([row], ['g'], False)
        y = target(ix)
        self.assertEqual(torch.bincount(y).tolist(), [30, 2, 1])
        paired, _ = training_pairs([row], ['g'])
        p = dict(H=rng.normal(size=(3, 16)), G=rng.normal(size=(4, 16)),
                 cmd=rng.normal(size=(4, 2)))
        x = {k: torch.tensor(row[k]) for k in ('H', 'G')}
        loss, loc, pair, _ = objective(x, ix, y, paired,
                                       {k: torch.tensor(v) for k, v in p.items()}, True)
        vu, z = evaluate(row, row, p, 'relation')
        joint = np.column_stack([np.zeros(33), vu[USE]])
        close(loss.item(), np.mean(np.logaddexp.reduce(joint, 1)-joint[np.arange(33), y.numpy()]))
        s = scores(d, z)
        close(loc.item(), np.mean([np.logaddexp.reduce(s[a])-s[a, j] for a, j in ((6, 3), (20, 7))]))
        delta = differences(d, 6, 20)[1]
        close(pair.item(), np.logaddexp(0, [-delta[3]@z[3], delta[7]@z[7]]).mean())

    def test_nonblock_is_not_support(self):
        d = dict(a=torch.tensor([0]), pos=torch.tensor([0]), truth=torch.tensor([0.]))
        with self.assertRaises(ValueError):
            target(d)

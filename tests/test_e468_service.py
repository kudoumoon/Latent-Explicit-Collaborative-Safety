import json
import unittest

import numpy as np
import torch

from experiments.E4_68A_relation import service as sv, train


def fixture():
    """Artificial replies only. The C5 pass count is used by reference validation."""
    torch.manual_seed(6801)
    torch.set_num_threads(1)
    service = sv.Service.__new__(sv.Service)
    service.raw = torch.randn(336, 9, 4, 2, 2, 4).bfloat16()
    service.geom = torch.randn(336, 3, 9, 12, dtype=torch.double)
    service.ids = np.broadcast_to(np.arange(18).reshape(2, 9), (168, 2, 9))
    service.base = np.full(sv.SHAPE, 'REJECT')
    service.base[..., 0] = 'PASS'
    service.base[:76] = 'PASS'
    service.bank = dict(counts=np.zeros((*sv.SHAPE, 9), dtype=np.int32),
                        refuted=np.zeros((*sv.SHAPE, 9), dtype=bool))
    service.bank['counts'][:12, :, 2, 4] = 1
    service.bank['refuted'][12:, :, 1:, 4] = True
    model = train.net.Reader('both', 4).double().eval()
    with torch.no_grad():
        # Exactly 0.5 for q, low risk. Both policy modes must buy the nominated tile.
        model.conditional.weight.zero_()
        model.conditional.bias.zero_()
        model.event.bias.fill_(-12.)
        model.source.bias.fill_(-12.)
    stat = train.stats(service.raw.double(), service.geom)
    service.models = [(model, stat)]*6
    return service


class SingleMovement(unittest.TestCase):
    def setUp(self):
        self.x = fixture()

    def test_sealed_replay_and_mixed(self):
        model, stats = self.x.models[0]
        arrays = train.forecast(model, *train.normalize(self.x.raw.double(), self.x.geom, stats))
        ref = sv.reference(self.x, {k: v.numpy() for k, v in arrays.items()})
        for key in [(0, 0, 2), (34, 1, 1), (34, 1, 2), (167, 0, 2), (167, 1, 0)]:
            for center in (False, True):
                row = self.x.read(*key, center=center)
                json.dumps(row, allow_nan=False)
                sv.verify(row, self.x, ref)
        row = self.x.read(34, 1, 2, True)
        self.assertEqual(row['reads'][0]['refuted'], [False, True, True])
        self.assertEqual(len(row['reads']), 2)
        self.assertNotEqual(row['post']['position'], 4)
        self.assertEqual(row['post']['q'], .5)
        row['post']['prefix_risk'][0] += .1
        with self.assertRaises(AssertionError):
            sv.verify(row, self.x, ref)

    def test_stop_on_positive(self):
        row = self.x.read(0, 0, 2, True)
        self.assertEqual(row['final'], 'REJECT')
        self.assertEqual(len(row['reads']), 1)
        self.assertNotIn('post', row)

    def test_no_access_reject_and_below_threshold(self):
        self.x.bank = {}
        self.assertEqual(self.x.read(167, 0, 2, True)['reads'], [])
        model = self.x.models[0][0]
        with torch.no_grad():
            model.conditional.bias.fill_(-12.)
        row = self.x.read(34, 0, 1)
        self.assertLess(row['prior']['risk'], .5)
        self.assertEqual(row['reads'], [])
        self.assertEqual(row['final'], 'PASS')
        with torch.no_grad():
            model.event.bias.fill_(12.)
        self.x.bank = dict(counts=np.zeros((*sv.SHAPE, 9), int),
                           refuted=np.zeros((*sv.SHAPE, 9), bool))
        self.assertEqual(len(self.x.read(34, 0, 1)['reads']), 1)

    def test_no_future_or_unpaid_effect(self):
        prior = self.x.read(34, 1, 1, True)
        self.x.geom[69, 2] = torch.nan
        self.x.geom[68] = torch.nan
        self.x.raw[68] = torch.nan
        allowed = [r['position'] for r in prior['reads']]
        for name, arr in self.x.bank.items():
            arr[34, 1, 2] = True
            arr[34, 1, :, ~np.isin(np.arange(9), allowed)] = True
        self.assertEqual(prior, self.x.read(34, 1, 1, True))
        self.assertTrue(all(len(r['count']) == 2 for r in prior['reads']))

    def test_request_bounds(self):
        for key in ((168, 0, 0), (1, 2, 0), (1, 0, -1), (1, 0, .6), (1, True, 0)):
            with self.assertRaises(ValueError):
                self.x.read(*key)

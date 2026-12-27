import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch, Mock

import torch

from scripts import gpu_prepared as prep
from experiments.E4_67C10_evidence.cross_predict import choices


class TestPrepared(unittest.TestCase):
    def test_cache_indices(self):
        from experiments.E4_67C10_evidence.cross_predict import windows
        for n in (90, 91, 4):
            src = list(range(n))
            actual = [(j, x) for start, batch in windows(src, 10)
                      for j, x in enumerate(batch, start)]
            self.assertEqual(actual, list(enumerate(src)))
        with self.assertRaises(ValueError):
            list(windows([0], 0))

    def test_reads(self):
        p = torch.zeros((34, 18720), dtype=torch.float64)
        a = torch.ones((34, 3), dtype=torch.float64)
        a[0] = 0
        p[:, -1] = .9
        v = choices(p, a)
        for k, n in [('one', 144), ('four', 36), ('block', 1)]:
            self.assertEqual(v[k].shape, (34, n))
            self.assertFalse(v[k][0].any())
            self.assertEqual(len(set(v[k][1])), n)
            self.assertIn(18719, v[k][1])
        self.assertEqual(v['one'][1, :12].tolist(), list(range(12)))

    def test_reject_nested(self):
        with patch.object(prep, '_LEASE', [4]):
            with self.assertRaises(ValueError):
                prep.prepared('.', 1, 'case', 1024, 10)

    def test_acquire_first(self):
        lib = Mock()
        lib.nvmlInit_v2.return_value = lib.nvmlShutdown.return_value = 0
        device = Mock(uuid='unit')
        device.sample.return_value = Mock(owned=1, peers=())
        calls = []
        with tempfile.TemporaryDirectory() as d, patch.object(prep, '_LEASE', []), \
                patch.dict(prep.os.environ, {'CUDA_VISIBLE_DEVICES': ''}), \
                patch.object(prep.c, 'CDLL', return_value=lib), \
                patch.object(prep, 'Device', return_value=device), \
                patch.object(prep, 'acquire', side_effect=lambda *args: calls.append(1) or [5]), \
                patch.object(torch.cuda, 'is_initialized', return_value=False), \
                patch.object(torch.cuda, 'init', side_effect=lambda: calls.append(2)), \
                patch.object(torch.cuda, 'mem_get_info', return_value=(100, 200)), \
                patch.object(torch.cuda, 'device_count', return_value=1):
            folder = Path(d)/'gpu-reserve'
            folder.mkdir()
            (folder/'config.json').write_text(json.dumps({'devices': {'0': 'unit'}}))
            status = prep.prepared(d, 0, 'case', 2048, 15)
            self.assertEqual(status['peers'], 0)
            self.assertEqual(calls, [1, 2])
            self.assertEqual(prep._LEASE, [5])

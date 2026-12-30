"""CPU only. Tiny grids, all 195 manifest entries, and native 2048-channel norms."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

from experiments.E4_52_history_binding.protocol import sha, store
from experiments.E4_68M_relations import wide_bank as w


def state(i, full):
    t = torch.arange(13).reshape(-1, 1, 1, 1)
    raw = {name: (i + t + 16*j).expand(13, 1, 2, 4).to(w.DT)
           for j, name in enumerate(('B9', 'B21', 'H'))}
    if full:
        raw['Z'] = torch.arange(13*2*32, dtype=w.DT).reshape(13, 1, 2, 32)
        return raw
    return {key: v[[0, 6, 9, 11, 12]] for key, v in raw.items()}


class WideBank(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        shape = patch.multiple(w, GRID=(1, 2), WIDTH=4)
        shape.start()
        self.addCleanup(shape.stop)

    def test_two_formats_and_four_ordered_slices(self):
        prep, data = self.root/'prep', self.root/'data'
        folders = [self.root/str(i) for i in range(5)]
        for folder in (prep, data/'sensors', *folders):
            folder.mkdir(parents=True)
        index = {f'{i:03d}': f'{i:064x}' for i in range(195)}
        store(prep/'index.json', {k: v for k, v in index.items() if int(k) < 39})
        store(data/'sensors/index.json', index)
        k = np.array([[312., 0., 311.5], [0., 180., 179.5], [0., 0., 1.]])
        np.savez(data/'public.npz', k=np.tile(k, (195, 1, 1)))
        old = dict(index=sha(prep/'index.json'))
        pin = sha(data/'sensors/index.json')
        store(data/'done.json', dict(index=pin, f3=old, public=sha(data/'public.npz')))
        for j, folder in enumerate(folders):
            start = j*39
            records = {}
            size = 0
            for i in range(start, start+39):
                key = f'{i:03d}'
                raw = state(i, j == 0)
                path = folder/(key+'.pt')
                torch.save(raw, path)
                frames = list(range(0, 49, 4)) if j == 0 else [0, 24, 36, 44, 48]
                m = dict(index=key, source=index[key], frame_ids=frames, slots=len(frames),
                         native_repeat=i == start, visual=['f'*64]*3, tail='e'*64,
                         model_k=[[.5, 0, .5], [0, .5, .5], [0, 0, 1]],
                         sha=sha(path), bytes=path.stat().st_size)
                if j == 0:
                    m['visual'][0] = w.tensor_sha(raw['Z'].permute(3, 0, 1, 2)[None])
                    m['tail'] = w.tensor_sha(raw['H'][-4:])
                else:
                    m['source_slots'] = 13
                meta = folder/(key+'.json')
                store(meta, m)
                size += m['bytes']
                records[key] = sha(meta)
            store(folder/'done.json', dict(start=start, end=start+39, records=records,
                  input=old['index'] if j == 0 else pin, bytes=size))

        with patch.object(w, 'PREPARED', sha(data/'done.json')), patch.object(
                w, 'inputs', return_value=old):
            bank = w.load_bank(data, prep, folders[0], folders[1:])
            self.assertEqual(bank.shape, (195, 5, 2, 12))
            self.assertEqual((bank.device.type, bank.dtype), ('cpu', torch.bfloat16))
            for i, row in enumerate(bank):
                expected = torch.cat(list(state(i, False).values()), -1).flatten(1, 2)
                self.assertTrue(torch.equal(row, expected))
            with self.assertRaisesRegex(ValueError, 'four M captures'):
                w.load_bank(data, prep, folders[0], folders[1:4])
            with self.assertRaisesRegex(ValueError, 'capture manifest'):
                w.load_bank(data, prep, folders[0], folders[:0:-1])

            # Reject even a re-sealed metadata edit with the wrong source, clock or camera.
            meta, seal = folders[1]/'039.json', folders[1]/'done.json'
            m, s = map(lambda p: json.loads(p.read_bytes()), (meta, seal))
            meta.write_text('{}')
            with self.assertRaisesRegex(ValueError, 'capture metadata'):
                w.load_bank(data, prep, folders[0], folders[1:])
            for change, reason in [(dict(source=index['040']), 'capture source'),
                                   (dict(native_repeat=False), 'pilot'),
                                   (dict(frame_ids=[0, 24, 32, 44, 48]), 'clock'),
                                   (dict(source_slots=5), 'clock'),
                                   (dict(model_k=k.tolist()), 'camera')]:
                meta.write_text(json.dumps({**m, **change}))
                s['records']['039'] = sha(meta)
                seal.write_text(json.dumps(s))
                with self.subTest(change=change), self.assertRaisesRegex(ValueError, reason):
                    w.load_bank(data, prep, folders[0], folders[1:])

    def test_invalid_payload_is_fatal(self):
        row = torch.empty(5, 2, 12, dtype=w.DT)
        path = self.root/'039.pt'
        raw = state(39, False)
        for change, reason in [(dict(Z=torch.zeros(1)), 'keys'),
                               (dict(B9=raw['B9'].float()), 'native grid'),
                               (dict(H=raw['H'][:4]), 'native grid'),
                               (dict(B21=raw['B21'].clone().fill_(float('nan'))), 'nonfinite')]:
            torch.save({**raw, **change}, path)
            meta = dict(index='039', slots=5, sha=sha(path))
            with self.subTest(reason=reason), self.assertRaisesRegex(ValueError, reason):
                w._copy(row, path, meta, False)
        with self.assertRaisesRegex(ValueError, 'capture payload'):
            w._copy(row, path, {**meta, 'sha': '0'*64}, False)


class Select(unittest.TestCase):
    def test_bitwise_per_layer_reference_and_order(self):
        bank = torch.randn(3, 5, 2, 6144, generator=torch.Generator().manual_seed(453)).bfloat16()
        original = bank.clone()
        expected = torch.stack([torch.cat([F.layer_norm(block.contiguous().float(), (2048,))
                                for block in row.split(2048, -1)], -1) for row in bank])
        for rows in (torch.tensor([2, 0, 2]), np.arange(3, dtype=np.int32)[::-1],
                     np.array([1], np.uint16), torch.empty(0, dtype=torch.int32)):
            actual = w.select(bank, rows, 'cpu')
            self.assertEqual(actual.dtype, torch.float32)
            self.assertTrue(torch.equal(actual, expected[rows.tolist()]))
        self.assertTrue(torch.equal(original, bank))

    def test_bad_rows_do_not_wrap_or_truncate(self):
        bank = torch.zeros(1, 5, 1, 6144, dtype=w.DT)
        for rows in (np.array([-1]), torch.tensor([1]), np.array([.5]),
                     torch.tensor([False]), torch.tensor([[0]])):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                w.select(bank, rows, 'cpu')

"""M7 CPU cache checks with all 39 histories on synthetic two-pixel grids."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

from experiments.E4_52_history_binding.protocol import sha, store
from experiments.E4_68M_relations import core_taps as c


class CoreTaps(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out, self.prep, self.cap = (Path(tmp.name)/s for s in ('out', 'prep', 'cap'))
        for folder in (self.out, self.prep, self.cap):
            folder.mkdir()
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        self.disk = patch.object(c.shutil, 'disk_usage', return_value=SimpleNamespace(free=2**38))
        self.space = self.disk.start()
        self.addCleanup(self.disk.stop)

    def fixture(self, width=4):
        grid = patch.multiple(c.w, GRID=(1, 2), WIDTH=width)
        grid.start()
        self.addCleanup(grid.stop)
        index = {f'{i:03d}': f'{i:064x}' for i in range(39)}
        store(self.prep/'index.json', index)
        k = [[312., 0., 311.5], [0., 180., 179.5], [0., 0., 1.]]
        np.savez(self.prep/'public.npz', k=np.tile(k, (39, 1, 1)))
        pin, public = sha(self.prep/'index.json'), sha(self.prep/'public.npz')
        store(self.prep/'done.json', dict(pin=c.PIN, order=c.F_ORDER, histories=39,
                                         index=pin, public=public))
        size, records = 0, {}
        rng = torch.Generator().manual_seed(453)
        for key, source in index.items():
            raw = {name: torch.randn(13, 1, 2, width, generator=rng).bfloat16()
                   for name in ('B9', 'B21', 'H')}
            raw['B9'][0, 0, 0, 0] = -0.
            raw['Z'] = torch.zeros(13, 1, 2, 32, dtype=torch.bfloat16)
            path = self.cap/(key+'.pt')
            torch.save(raw, path)
            meta = self.cap/(key+'.json')
            store(meta, dict(index=key, source=source, slots=13, frame_ids=list(range(0, 49, 4)),
                             model_k=[[.5, 0, .5], [0, .5, .5], [0, 0, 1]],
                             native_repeat=key == '000', tail=c.w.tensor_sha(raw['H'][-4:]),
                             visual=[c.w.tensor_sha(raw['Z'].permute(3, 0, 1, 2)), 'a'*64, 'b'*64],
                             sha=sha(path), bytes=path.stat().st_size))
            records[key] = sha(meta)
            size += path.stat().st_size
        store(self.cap/'done.json', dict(input=pin, start=0, end=39, records=records, bytes=size))
        pins = patch.multiple(c, CAPTURE=sha(self.cap/'done.json'), F_INDEX=pin, F_PUBLIC=public)
        pins.start()
        self.addCleanup(pins.stop)

    def test_round_trip_and_per_layer_reference(self):
        self.fixture(2048)
        c.main(self.out, self.prep, self.cap)
        receipt = self.out/'done.json'
        meta = json.loads(receipt.read_bytes())
        self.assertEqual(len(meta['files']), 39)
        self.assertEqual(meta['frame_ids'], [0, 24, 36, 44, 48])
        self.assertEqual(meta['shape'], [39, 5, 2, 6144])
        expected = []
        for i in range(39):
            name = f'{i:03d}.pt'
            path = self.out/name
            self.assertEqual(path.stat().st_mode & 0o077, 0)
            self.assertEqual(meta['files'][name], sha(path))
            self.assertEqual(meta['sources'][name], sha(self.cap/name))
            state = torch.load(self.cap/name, weights_only=True)
            blocks = [state[k][[0, 6, 9, 11, 12]].reshape(5, 2, 2048)
                      for k in ('B9', 'B21', 'H')]
            row = torch.load(path, weights_only=True)
            self.assertEqual(row.dtype, torch.bfloat16)
            self.assertEqual(row.untyped_storage().nbytes(), 5*2*6144*2)
            self.assertTrue(torch.equal(row.view(torch.int16), torch.cat(blocks, -1).view(torch.int16)))
            expected.append(torch.cat([F.layer_norm(b.float(), (2048,)) for b in blocks], -1))
        self.cap.rename(self.cap.with_name('unavailable'))
        self.prep.rename(self.prep.with_name('unavailable_prep'))
        bank = c.load(self.out, 'cpu')
        self.assertEqual(bank.dtype, torch.float32)
        self.assertTrue(torch.equal(bank.view(torch.int32), torch.stack(expected).view(torch.int32)))

        for field in ('capture', 'script', 'reader', 'public', 'frame_ids', 'layers'):
            receipt.write_text(json.dumps({**meta, field: None}))
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, 'edition'):
                c.load(self.out, 'cpu')
        receipt.write_text(json.dumps(meta))
        with (self.out/'000.pt').open('r+b') as stream:
            stream.write(b'!')
        with self.assertRaisesRegex(ValueError, 'cache digest'):
            c.load(self.out, 'cpu')

    def test_explicit_archive_rejects_every_other_receipt(self):
        self.fixture()
        c.main(self.out, self.prep, self.cap)
        for version in ('m68taps1', 'other'):
            with self.assertRaisesRegex(ValueError, 'pinned F3 receipt'):
                c.load(self.out, 'cpu', producer=version)

    def test_reserve_before_reading_any_input(self):
        self.space.return_value = SimpleNamespace(free=50*2**30 + 1)
        with self.assertRaisesRegex(ValueError, 'disk reserve'):
            c.main(self.out, self.prep, self.cap)
        self.assertFalse(list(self.out.iterdir()))

    def test_raw_drift_stops_without_sealing_or_overwriting(self):
        self.fixture()
        with patch.object(c, 'CAPTURE', '0'*64), self.assertRaisesRegex(ValueError, 'edition'):
            c.main(self.out, self.prep, self.cap)
        with (self.cap/'001.pt').open('r+b') as stream:
            stream.write(b'!')
        with self.assertRaisesRegex(ValueError, 'capture payload 001'):
            c.main(self.out, self.prep, self.cap)
        self.assertEqual(list(self.out.iterdir()), [self.out/'000.pt'])
        with self.assertRaisesRegex(ValueError, 'fresh output'):
            c.main(self.out, self.prep, self.cap)

    def test_signed_zero_change_is_detected_on_readback(self):
        self.fixture()
        original = c.atomic

        def changed(path, row):
            copy = row.clone()
            copy[0, 0, 0] = 0.
            original(path, copy)

        with patch.object(c, 'atomic', changed), self.assertRaisesRegex(ValueError, 'round trip'):
            c.main(self.out, self.prep, self.cap)
        self.assertFalse((self.out/'done.json').exists())

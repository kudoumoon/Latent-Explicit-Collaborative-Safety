import unittest
from dataclasses import replace
import numpy as np
from wms.band import BandMemory, bound, encode, decode
from wms.spatial import FREE, Body, observe
from scripts.memory_replay import packets


class BandTests(unittest.TestCase):
    def test_budget(self):
        self.assertEqual(bound(), (5726, 13639))
        self.assertEqual(bound(True), (5425, 13000))
        self.assertLess(bound()[1]+96*36+64, 19520)

    def test_exact_codes(self):
        f = np.zeros(41*41*7, FREE)
        f['cell'] = np.indices((41, 41, 7)).reshape(3, -1).T + [-20, -20, 4]
        f['pixel'] = np.arange(len(f)) % 4800
        f['t'] = np.arange(len(f)) % 25
        f['pixel'][0] = 4799
        for codec in ('band', 'sparse'):
            for n in (0, 1, 7, 8, 5726, len(f)):
                data = encode(f[:n], (0., 0., 1.), 24, codec)
                np.testing.assert_array_equal(decode(data, (0., 0., 1.), 24, codec), f[:n])
            with self.assertRaises(ValueError):
                encode(f, (0., 0., 1.), 25, codec)
            with self.assertRaises(ValueError):
                encode(f[[1, 1]], (0., 0., 1.), 24, codec)

    def test_state(self):
        mem = BandMemory(96)
        for packet in packets():
            obs = observe(packet['frame'], **packet['sensor'])
            event = mem.update(obs, [1., 0., 0.])
            self.assertLessEqual(event['payload'], 19520)
            self.assertEqual(len(mem._core.snapshot().free), 0)
            before = mem.snapshot().digest()
            for k, path in packet['candidates'].items():
                mem.query(k, path)
            self.assertEqual(before, mem.snapshot().digest())
            if packet['actual']:
                mem.commit(**packet['actual'])
        with self.assertRaises(ValueError):
            mem.query('wrong', path, Body(radius=.30))
        with self.assertRaises(ValueError):
            mem.update(replace(obs, depth=obs.depth[:12]), [1., 0., 0.])

    def test_failed_update_preserves_packed_state(self):
        mem = BandMemory()
        p, q = packets()
        mem.update(observe(p['frame'], **p['sensor']), [1., 0., 0.])
        mem.commit(**p['actual'])
        digest = mem.snapshot().digest()
        with self.assertRaises(ValueError):
            mem.update(observe(q['frame'], **q['sensor']), [0., 0., 0.])
        self.assertEqual(len(mem._core.snapshot().free), 0)
        self.assertEqual(mem.snapshot().digest(), digest)

"""Synthetic C11-D archive tests. No benchmark files or model weights."""
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from experiments.E4_67C11_value import ray_extract as rx
from wms.smb_counterfactual import action_order


def bank(group):
    lengths = np.array([1., 0.]+[.25]*9+[.5]*9+[.75]*9+[1.]*5)
    angles = np.deg2rad([0, 0]+[-45, -30, -20, -10, 0, 10, 20, 30, 45]*3
                        + [-45, -30, -20, -10, 10])
    raw = lengths[:, None]*np.stack([np.sin(angles), np.zeros(34), np.cos(angles)], -1)
    served = raw[action_order(group)]
    order = rx.canon(served)
    return served[order], order.tolist()


class RegistrationTests(unittest.TestCase):
    def test_triad_order_and_same_addresses(self):
        rows = [dict(group=f'CF{j//3:04d}', query=str(j//3), trial=f't{j}',
                     split='train' if j < 231 else 'dev') for j in range(321)]
        rng = np.random.default_rng(90453)
        train, dev = rows[:231], rows[231:]
        rng.shuffle(train)
        rng.shuffle(dev)
        mapping, checks = {}, {}
        for key, r in zip(rx.KEYS, train+dev, strict=True):
            a, order = bank(r['group'])
            mapping[key] = dict(order=order, trial=r['trial'], split=r['split'])
            checks[key] = (a, r['group'], r['query'])

        def roster(_, split):
            return [r for r in rows if r['split'] == split]

        with patch.object(rx, 'catalog', side_effect=roster):
            routed = rx.routes(None, mapping)
            mapping['000'], mapping['001'] = mapping['001'], mapping['000']
            with self.assertRaisesRegex(ValueError, 'dispatch'):
                rx.routes(None, mapping)
        self.assertEqual(len(rx.verify_triads(routed, checks)), 321)
        a, check, query = checks['017']
        for bad, why in (((a, 'different', query), 'triad'),
                         ((a, check, 'wrong'), 'terminal'), ((a[::-1], check, query), 'CF')):
            with self.assertRaisesRegex(ValueError, why):
                rx.verify_triads(routed, {**checks, '017': bad})
        del checks['320']
        with self.assertRaisesRegex(ValueError, 'complete roster'):
            rx.verify_triads(routed, checks)

    def test_pilot_coverage_and_pins(self):
        with TemporaryDirectory() as folder:
            prep, pilot, full = (Path(folder)/name for name in ('p', 'one', 'rest'))
            for path in (prep, pilot, full, prep/'geo', prep/'vision'):
                path.mkdir()
                (path/'exit').write_text('0\n')
            index = {k: 'a'*64 for k in rx.KEYS}
            for path in (prep/'geo/index.json', prep/'vision/index.json', prep/'private.json'):
                rx.save(path, index)
            rx.save(prep/'done.json', dict(histories=321, mapping=rx.sha(prep/'private.json'),
                    geo=rx.sha(prep/'geo/index.json'), vision=rx.sha(prep/'vision/index.json')))
            rx.save(pilot/'index.json', {'000': index['000']})
            rx.save(pilot/'done.json', dict(start=0, end=1, input=rx.sha(pilot/'index.json'),
                                            records={'000': 'b'*64}))
            del index['000']
            rx.save(full/'done.json', dict(start=1, end=321, input=rx.sha(prep/'vision/index.json'),
                                          records=index))
            pins = {k: rx.sha(path/'done.json') for k, path in
                    [('prep1', prep), ('pilot1', pilot), ('full1', full)]}
            with patch.object(rx, 'PINS', pins):
                _, jobs = rx.admission(prep, pilot, full)
                self.assertEqual(len(jobs), 321)
                self.assertEqual(jobs[0].capture, pilot)
                self.assertEqual(jobs[-1].capture, full)
                (full/'exit').write_text('1')
                with self.assertRaisesRegex(ValueError, 'exit'):
                    rx.admission(prep, pilot, full)
                (full/'exit').write_text('0')
                (pilot/'done.json').write_text('{}')
                with self.assertRaisesRegex(ValueError, 'digest'):
                    rx.admission(prep, pilot, full)
                (pilot/'done.json').write_text('{"start":0,"end":2}')
                pins['pilot1'] = rx.sha(pilot/'done.json')
                with self.assertRaisesRegex(ValueError, 'pilot coverage'):
                    rx.admission(prep, pilot, full)

    def test_numeric_round_trip_and_single_reader(self):
        with TemporaryDirectory() as folder:
            base = Path(folder)
            for name in ('geo', 'vision', 'features'):
                (base/name).mkdir()
            a, _ = bank('CF0000')
            k = np.array([[200., 0., 311.5], [0., 200., 179.5], [0., 0., 1.]])
            calib = dict(K_rgb=k, t_s=np.arange(49)/24, camera_cv=np.tile(np.eye(4), (49, 1, 1)))
            rgb = np.broadcast_to(np.uint8(0), (49, 360, 624, 3))
            d = np.broadcast_to(np.float32(2.), (49, 360, 624))
            gp, vp = base/'geo/001.npz', base/'vision/001.npz'
            np.savez_compressed(gp, **calib, actions_m=a, depth_m=d)
            np.savez_compressed(vp, **calib, rgb=rgb)
            src = rx.Source('001', base, base, rx.sha(gp), rx.sha(vp), 'unused')
            calls = []

            def render(rays, **inputs):
                calls.append(len(rays.row))
                self.assertEqual(set(inputs), {'depth_m', 'rgb', 'H', 'Z'})
                z = rays.z[:, -1, 4, -1:]
                return {key: np.repeat(z, n, axis=1) for key, n in rx.BLOCKS.items()}

            with patch.object(rx, '_state', return_value={'H': None, 'Z': None}), \
                    patch.object(rx, 'features', side_effect=render):
                key, pin, actions, _, query = rx.extract_one(src, base)
                self.assertEqual(calls, [34, 34, 1])
                self.assertEqual(query, hashlib.sha256(rgb[-1].tobytes()+d[-1].tobytes()).hexdigest())
                self.assertEqual(key, '001')
                np.testing.assert_array_equal(actions, a)
                x = rx.read_one(base, key, pin)
                np.testing.assert_array_equal(x['H'][:, 0], a[:, 2])
                with self.assertRaises(FileExistsError):
                    rx.extract_one(src, base)
            with self.assertRaisesRegex(ValueError, 'digest'):
                rx.read_one(base, key, 'a'*64)
            with self.assertRaisesRegex(ValueError, 'range'):
                rx.read_one(base, '321', pin)
            with self.assertRaisesRegex(ValueError, 'canonical'):
                rx._validate(dict(x, actions=a[::-1]))
            with self.assertRaisesRegex(ValueError, 'layout'):
                rx._validate(dict(x, extra=np.ones(1)))
            with self.assertRaisesRegex(ValueError, 'boundary'):
                rx._npz(vp, src.vision, (*rx.CAL, 'depth_m'))

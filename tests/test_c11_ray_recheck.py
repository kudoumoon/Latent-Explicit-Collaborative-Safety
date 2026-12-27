"""Synthetic C11-D0 integrity checks. No model, benchmark or result files."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from experiments.E4_67C11_value import ray_extract as rx, ray_recheck as rr


def synthetic_actions():
    angles = np.deg2rad([0, 0]+[-45, -30, -20, -10, 0, 10, 20, 30, 45]*3
                        + [-45, -30, -20, -10, 10])
    lengths = np.array([1., 0.]+[.25]*9+[.5]*9+[.75]*9+[1.]*5)
    raw = lengths[:, None]*np.stack([np.sin(angles), np.zeros(34), np.cos(angles)], -1)
    return raw[rx.canon(raw)]


class RecheckTests(unittest.TestCase):
    def setUp(self):
        work = TemporaryDirectory()
        self.addCleanup(work.cleanup)
        base = Path(work.name)
        self.old, self.new, self.diff = old, new, diff = [base/k for k in ('ray1', 'fixed', 'diff')]
        for folder in (old, new, diff, old/'features', base/'geo'):
            folder.mkdir()
        (old/'commit').write_text(rr.RAY1)
        (old/'exit').write_text('0')
        (new/'commit').write_text(rr.FIX)
        calib = dict(K_rgb=np.array([[200., 0., 311.5], [0., 200., 179.5], [0., 0., 1.]]),
                     camera_cv=np.tile(np.eye(4), (49, 1, 1)), t_s=np.arange(49)/24)
        a = synthetic_actions()
        r = rr.addresses(**calib, actions_m=a)
        geo = base/'geo/000.npz'
        np.savez(geo, **calib, actions_m=a, depth_m=np.zeros(1))
        self.job = rx.Source('000', base, base, rr.digest(geo), '', '')
        self.x = x = {k: np.zeros((34, n)) for k, n in rx.BLOCKS.items()}
        x.update(rr.features(r), actions=a)
        for k in rr.POSITION:
            index = np.flatnonzero(x[k].reshape(-1, 4)[:, 3])[0]*4+3
            x[k].flat[index] = np.nextafter(x[k].flat[index], np.inf)
        self.proof = rr.fingerprint(dict(**calib, **vars(r), actions=a, last_depth=x['last_depth'],
                                         **{k: x[k] for k in rr.POSITION}))
        self.pin = self.seal(old, x)
        # The single-row fixtures test per-file integrity. Exercise all 107
        # triads separately, including all 321 identities and both splits.
        keys = patch.object(rx, 'KEYS', ('000',))
        keys.start()
        self.addCleanup(keys.stop)

    def seal(self, folder, row):
        (folder/'features').mkdir(exist_ok=True)
        path = folder/'features/000.npz'
        np.savez(path, **row)
        address = rr.dump(folder/'addresses.json', {'000': self.proof})
        (folder/'exit').write_text('0')
        return rr.dump(folder/'done.json', dict(stage='C11D', inputs=rx.PINS, a0=rr.A0, workers=4,
                       addresses=address, records={'000': rr.digest(path)}, blocks=rx.BLOCKS,
                       train=231, dev=90, triads=107))

    def test_derive_recomputes_only_angles_and_round_trips(self):
        with patch.object(rx, 'admission', return_value=({}, [self.job])), \
                patch.object(rx, 'routes', return_value={'000': ('uid', 'query', list(range(34)))}), \
                patch.object(rr, 'verified_bank'), patch.object(rr, '_verify_triads') as triads, \
                redirect_stdout(io.StringIO()):
            rr.derive(self.new, self.old, self.pin, None, None, None, None)
        (self.new/'exit').write_text('0')
        pin = rr.digest(self.new/'done.json')
        done, proof = rr._sealed(self.new, pin)
        self.assertEqual(done['parent']['done_sha256'], self.pin)
        self.assertEqual(done['parent']['commit'], rr.RAY1)
        self.assertNotEqual(proof['000'], self.proof)
        self.assertEqual(triads.call_args.args[0]['uid'][0][:2], (self.proof, proof['000']))
        rr.compare(self.diff, self.old, self.new, pin, self.pin)
        report = json.loads((self.diff/'comparison.json').read_bytes())
        self.assertTrue(report['new']['derived'])
        self.assertEqual(report['non_angle_elements'], 0)
        for k, r in report['blocks'].items():
            self.assertEqual(r['changed_histories'], int(k in rr.POSITION))
            self.assertEqual(r['changed_elements'], int(k in rr.POSITION))
        self.assertFalse((self.diff/'done.json').exists())

    def test_bad_exit_receipt_or_parent_never_starts_derived_export(self):
        def reject(why, pin):
            with self.assertRaisesRegex(ValueError, why):
                rr.derive(self.new, self.old, pin, None, None, None, None)
            self.assertFalse((self.new/'features').exists())
            self.assertFalse((self.new/'done.json').exists())

        reject('digest', '0'*64)
        (self.old/'addresses.json').write_text('{}')
        reject('digest', self.pin)
        (self.old/'commit').write_text(rr.FIX)
        reject('commit', self.pin)
        (self.old/'commit').write_text(rr.RAY1)
        (self.old/'exit').write_text('1')
        reject('exit', self.pin)
        (self.old/'done.json').unlink()
        reject('exit', None)

    def test_unsealed_comparison_only_and_non_angle_report(self):
        changed = {k: x.copy() for k, x in self.x.items()}
        i, j = np.argwhere(changed['position'][:, ::4] == 0)[0]
        changed['position'][i, 4*j] = -0.
        changed['H'][17, 0] = 1.
        changed['last_position'][1, 7] = 2.
        pin = self.seal(self.new, changed)
        with self.assertRaisesRegex(ValueError, 'unsealed'):
            rr.compare(self.diff, self.old, self.new, pin)
        (self.old/'done.json').unlink()
        (self.old/'exit').write_text('1')
        with self.assertRaisesRegex(ValueError, 'non-angular'):
            rr.compare(self.diff, self.old, self.new, pin)
        report = json.loads((self.diff/'comparison.json').read_bytes())
        self.assertIsNone(report['ray1']['done_sha256'])
        self.assertEqual(report['non_angle_elements'], 2)
        self.assertEqual(report['blocks']['H']['by_history']['000']['max_abs'], 1.)
        self.assertEqual(report['blocks']['position']['non_angle_elements'], 1)
        self.assertEqual(report['blocks']['position']['max_abs'], 0.)
        self.assertEqual(report['blocks']['last_position']['changed_elements'], 1)
        self.assertFalse((self.diff/'done.json').exists())

    def test_original_fingerprint_order_and_invariance(self):
        with self.assertRaisesRegex(ValueError, 'fingerprint'):
            rr._recompute(self.job, self.x, 'wrong')
        with self.assertRaisesRegex(ValueError, 'action mismatch'):
            rr._recompute(self.job, dict(self.x, actions=self.x['actions'][::-1]), self.proof)
        for call, reason in ((1, 'non-angular'), (2, 'action dependence'), (3, 'action dependence')):
            render = rr.features
            calls = []

            def drifting(rays):
                calls.append(len(rays.z))
                result = render(rays)
                if len(calls) == call:
                    result['position'][0, 0] += 1.
                return result

            with patch.object(rr, 'features', side_effect=drifting), self.assertRaisesRegex(ValueError, reason):
                rr._recompute(self.job, self.x, self.proof)
            self.assertEqual(calls, [34, 34, 1][:call])

    def test_full_triad_set_checks_both_proofs(self):
        groups = {i: [('old', 'new', 'query', i < 77)]*3 for i in range(107)}
        rr._verify_triads(groups)
        for bad in (('mismatch', 'new', 'query', True), ('old', 'mismatch', 'query', True),
                    ('old', 'new', 'query', False)):
            with self.assertRaisesRegex(ValueError, 'triad mismatch'):
                rr._verify_triads({**groups, 0: [bad, *groups[0][1:]]})
        del groups[0]
        with self.assertRaisesRegex(ValueError, 'triad mismatch'):
            rr._verify_triads(groups)

    def test_extra_or_missing_archive_and_corrupt_bytes(self):
        target = self.old/'features/000.npz'
        target.write_bytes(b'corrupt')
        pin = self.seal(self.new, self.x)
        with self.assertRaisesRegex(ValueError, 'digest'):
            rr.compare(self.diff, self.old, self.new, pin, self.pin)
        target.rename(self.old/'features/001.npz')
        with self.assertRaisesRegex(ValueError, r'missing .*000.*extra .*001'):
            rr.compare(self.diff, self.old, self.new, pin, self.pin)
        self.assertFalse((self.diff/'comparison.json').exists())

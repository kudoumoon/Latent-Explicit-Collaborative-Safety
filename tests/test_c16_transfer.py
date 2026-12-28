import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from experiments.E4_67C16_value import exchange as e


def synthetic():
    pose = np.eye(4)
    pose[:3] = [[1, 0, 0, 0], [0, 0, 1, -.3], [0, -1, 0, 1]]
    cam = dict(camera_cv=np.tile(pose, (13, 1, 1)), K_rgb=e.d.K, t_s=np.arange(13)/24,
               rgb=np.zeros((13, 480, 832, 3), dtype=np.uint8))
    loc = np.array([7*26+10, 7*26+15])
    axes = np.array([[-.17, .6], [.17, .6]])
    obs = dict(loc=loc, axes=axes/np.linalg.norm(axes, axis=1, keepdims=True),
               dep=np.full((13, 60, 80), 3.), old=np.full((480, 832), 3.))
    fresh = np.full_like(obs['old'], 3.)
    tokens = np.zeros((2, 30, 52, 3))
    for x in (10, 15):
        for t, col in enumerate((x, x+1)):
            (obs['old'], fresh)[t][224:256, 32*col:32*col+32] = .9
            cam['rgb'][4+4*t, 224:256, 32*col:32*col+32] = 180
            tokens[t, 14:16, 2*col:2*col+2] = 1
    row = dict(query=[[dict(decision='PASS', gap=g) for _ in range(3)] for g in (.6, .1)],
               simple=[dict(wide=.6), dict(wide=.1)], loc=loc.tolist())
    entry = dict(prefix=hashlib.sha256(cam['rgb'][:5].tobytes()).hexdigest())
    r = e.record(row, cam, obs, tokens, tokens, entry)
    return r, fresh


class TransferTest(unittest.TestCase):
    def test_frame_and_slot_controls(self):
        r, _ = synthetic()
        w = r['windows'][0]
        donors = [dict(w, H=w['H'][:, ::-1, ::-1], Z=w['Z'].copy()) for _ in e.OFFSETS]
        for item in donors:
            item['Z'][1] = item['Z'][1, :, ::-1]
        p, scores, changed = e.propose(w, donors, np.ones(3, bool))
        selections = dict(zip(e.METHODS, p, strict=True))
        anchor = w['ids'][4]
        for name in ('H', 'Z', 'rgb_arrival', 'rgb_contrast', 'rgb_fg', 'rgb_edge', 'Z_old_1'):
            self.assertEqual(selections[name], anchor+1)
        for name in ('H_review_1', 'Z_review_1', 'Z_both_6'):
            self.assertEqual(selections[name], anchor-1)
        self.assertFalse(changed[1, :, 0].any())
        self.assertTrue(changed[1, :, 1].all())
        self.assertEqual(selections['H_old_self'], anchor)
        donors[0]['Z'][0, 0, 0, 0] += 1
        with self.assertRaisesRegex(ValueError, 'nonidentical'):
            e.propose(w, donors, np.ones(3, bool))

    def test_exchange_operand_order(self):
        rng = np.random.default_rng(3)
        slots = rng.normal(size=(7, 2, 6, 6, 3))
        weights = rng.uniform(size=(6, 6))
        actual = e.exchange(weights, slots[0], slots[1:])
        for i in range(6):
            for j, (a, b) in enumerate(((i+1, 0), (0, i+1), (i+1, i+1))):
                expected = e.d.template(weights, np.stack([slots[a, 0], slots[b, 1]]))
                np.testing.assert_array_equal(actual[2+j*6+i], expected)

    def test_registration_and_scope(self):
        r, fresh = synthetic()
        for key in ('common', 'prefix', 'z_old'):
            with self.assertRaisesRegex(ValueError, key):
                list(e.plan_group([r]*6+[dict(r, **{key: 'mismatch'})], 0))
        r['base'][0, -1] = 'REJECT'
        r['windows'][0]['coarse'][0, 4, 2] = 1
        group = list(e.plan_group([r]*7, 14))
        for i, row in enumerate(group):
            self.assertEqual(set(row['donors']), set(range(14, 21))-{14+i})
        item = group[0]
        wide, left, right = item['picks'][:, e.METHODS.index('H')]
        a, b = item['ids'][:, 4]
        self.assertEqual((wide, left, right), (a+1, a, b+1))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            np.savez(path/'new000.npz', fresh=fresh)
            (path/'exit').write_text('0\n')
            manifest = path/'manifest.sha256'
            manifest.write_text(''.join(f'{e.digest(f)}  {f.name}\n' for f in path.iterdir()))
            with patch.dict(e.d.RUNS, {'panel': ('.', e.digest(manifest))}):
                panel = e.d.Archive(path, 'panel')
                arrays = {k: np.array([v]) for k, v in item.items()}
                pin = e.d.seal(path/'addresses.npz', arrays)
                inputs = e._npz(path/'addresses.npz', pin, arrays)
                result = e.reread(panel, inputs)
                self.assertTrue((result['verdict'][0, 0, :, 1] == 'PASS').all())
                hit = result['witness'][0, :, e.METHODS.index('H')]
                self.assertTrue(hit[0, 0, 1] and hit[1, 1, 1])
                self.assertFalse(hit[1, 0].any())
                (path/'new000.npz').write_bytes(b'corrupt')
                with self.assertRaises(ValueError):
                    e.reread(panel, inputs)

    def test_event_partition_and_recipient_weighting(self):
        events = np.array(['static', 'remove1', 'color0', 'move1'])
        masks = e.strata(events)
        self.assertEqual(np.argwhere(masks['move']).tolist(), [[3, 1, 0]])
        self.assertEqual(np.argwhere(masks['remove_opposite']).tolist(), [[1, 0, 0]])
        gain = np.zeros((4, 2, 3))
        gain[3, 1, :2] = [1/6, 5/6]
        passed = np.zeros_like(gain, bool)
        passed[3, 1, 0] = True
        result = e.breakdown(gain, gain*0, masks, passed, np.array([0, 1, 2, 4]))
        self.assertEqual(result['events']['move'], [1., 0., 1/6, 0.])
        self.assertEqual(result['family'][0], [0., 1.])
        json.dumps(result, allow_nan=False)

    def test_witness_and_decision_are_distinct(self):
        events = np.tile(['static', 'remove0', 'remove1', 'color0', 'color1', 'move0', 'move1'], 24)
        n, m = len(events), len(e.METHODS)
        truth = np.full((n, 2, 3), 'FREE', dtype='<U11')
        side = np.zeros(n, int)
        for i, name in enumerate(events):
            if name.startswith('move'):
                side[i] = int(name[-1])
                truth[i, side[i], 1:] = 'PENETRATION'
        base = np.where(truth == 'FREE', 'PASS', 'REJECT')
        proof = np.zeros((n, 2, m, 2, 3), bool)
        proof[:] = (truth == 'PENETRATION')[:, None, None]
        proof[np.flatnonzero(np.char.startswith(events, 'move'))[:10], :, 0] = False
        picks = np.zeros((n, 3, m), int)
        raw = dict(truth=truth, group=np.arange(n)//7, event=events, side=side, base=base,
                   verdict=np.where(proof, 'REJECT', base[:, None, None]), witness=proof,
                   picks=picks, count=np.zeros((n, 3, m, 3), int), ids=np.zeros((n, 2, 9), int),
                   changed=np.zeros((n, 2, 2, 6, 2), bool))
        report = e.summary(raw)
        for budget in e.BUDGETS:
            result = report[budget]['results']['H']
            self.assertEqual((result['move_in'], result['move_out'], result['fixed']), (76, 20, 0))
            self.assertEqual(report[budget]['vs_anchor']['H']['total'], [20., 0., 0., 0.])
        json.dumps(report, allow_nan=False)

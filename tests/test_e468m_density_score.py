import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from experiments.E4_68M_relations import density_score as ds


def fixture():
    code = np.array([[2, 0, 1, 3], [0, 0, 1, 1], [2, 0, 1, 3], [0, 0, 1, 1]])
    local = np.full((*code.shape, 5), -1, np.int8)
    local[..., 0] = code >= 2
    local[..., 1] = 0
    source = np.zeros((3, 4, 5), np.float32)
    source[:, :, 3] = -np.log(3.)
    panel = dict(code=code, component=np.arange(4), fold=np.arange(4), source=source,
                 contact=np.zeros_like(code, bool), local=local,
                 masks_active=np.tile([True, True, True, False, False], (4, 1)),
                 swap=np.array([[0, 0, 1, 0], [2, 0, 3, 0]]),
                 alt=np.array([[0, 0, 0, 1], [2, 0, 2, 1], [2, 2, 2, 1]]))
    panel.update({k: np.empty((0, 4), int) for k in ('same', 'reverse', 'release')})
    panel['stable'] = np.broadcast_to(np.where(code % 2, .9, .01), (3, *code.shape))
    panel['stable_hy_repeat_risk'] = panel['stable']
    panel['activity_hy_repeat_risk'] = np.zeros_like(panel['stable'])
    fields = {k: np.zeros_like(local, np.float32) for k in ds.VARIANTS}
    fields['original'][2, 0, 0] = .5
    fields['match'][0, 0, 0] = .5
    fields['trust'][0, 0, 3] = .25
    fields['both'][0, 0, 0] = .5
    fields['both'][1, 0, 3] = .25
    models = {}
    for cal, w in [('old', 6.), ('new', 10.)]:
        q = fields[ds.NATIVE[cal]]
        risk = (1./(1.+np.exp(2.-w*q.max(-1)))).astype(np.float32)
        models[cal] = [dict(support=q, activity=risk, weight=np.full(4, w), bias=np.full(4, -2.))
                       for _ in ds.rs.SEEDS]
    return panel, models, {k: [v]*3 for k, v in fields.items()}


def native(folder, panel, rows):
    cases = dict(panel)
    ranks = ds.rs.ranks(rows, 'hy_rigid', panel, cases)
    scores, counts = {}, {}
    seed_rows = [ds.rs.intervene(r, panel) for r in rows]
    for law in ds.rs.LAWS:
        f = panel['stable'] if law == 'stable' else 0.
        raw = {k: f+(1.-f)*np.stack([r[k] for r in seed_rows]) for k in seed_rows[0]}
        cases.update({f'{law}_hy_rigid_{k}': v for k, v in raw.items()})
        stats = {}
        for i, tag in enumerate(ds.rs.TAGS):
            base = panel[f'{law}_hy_repeat_risk']
            ref = base.mean(0) if tag == 'mean' else base[i]
            values = ds.rs.measurements(panel, ds.rs.select(raw, i), ref, law == 'activity', ranks[i])
            stats[tag] = ds.rs.summarize(values, panel['component'], counts, law)
        scores[law] = dict(hy=dict(rigid=stats))
    np.savez(folder/'cases.npz', **cases)
    return dict(methods=scores, denominators=counts, pin='pin', order='order',
                components=panel['component'].tolist())


class DensityScore(unittest.TestCase):
    def test_vote_mass_is_per_history_and_excludes_unavailable(self):
        member = np.array([[True, False, False], [True, True, False]])
        available = np.tile([True, True, False], (2, 3, 1))
        vote = available.astype(float)*.5000001
        effective = np.full((2, 3), 2.)
        result = ds.vote_fields(vote, effective, available, member)
        np.testing.assert_array_equal(result['member_mass'][:, 0], [.5, 1.])
        cases = {}
        summary = ds.summarize_votes({'new': [result]*3}, 'hy', cases)
        self.assertEqual(summary['new']['mean']['member_mass'], .75)
        self.assertEqual(cases['hy_new_effective'].shape, (3, 2, 3))
        with self.assertRaisesRegex(ValueError, 'effective sample size'):
            ds.vote_fields(vote, effective+1., available, member)
        vote[0, 0] = [.5, .4, .1]
        with self.assertRaisesRegex(ValueError, 'vote mask'):
            ds.vote_fields(vote, effective, available, member)

    def test_support_must_preserve_source_gate(self):
        panel, _, support = fixture()
        q = support['both'][0].copy()
        with patch.multiple(ds.rs, SHAPE=(4, 4), SIZE=5):
            ds.verify_support(q, panel['source'][0])
            q[0, 0, 0] += 5.e-7
            ds.verify_support(q, panel['source'][0])
            q[0, 0, 0] += 1.e-4
            with self.assertRaisesRegex(ValueError, 'identity gate'):
                ds.verify_support(q, panel['source'][0])

    def test_recalibration_changes_distractor_without_true_recovery(self):
        panel, models, support = fixture()
        old = ds.replay(panel, models['old'], support['trust'])
        new = ds.replay(panel, models['new'], support['trust'])
        self.assertTrue((old['risk'][:, 0, 0] < .5).all())
        self.assertTrue((new['risk'][:, 0, 0] >= .5).all())
        np.testing.assert_array_equal(new['risk'], new['removed'])
        flips = ds.changes(panel['code'], ds.rs.select(old, 3), ds.rs.select(new, 3), True)
        self.assertEqual(flips['gained'], [[0, 0]])
        self.assertFalse(flips['gained_decisive'])

    def test_changed_peak_keeps_seed_law_and_native_precision(self):
        panel, models, support = fixture()
        rows = models['old']
        rows[0]['activity'] = np.nextafter(rows[0]['activity'], np.float32(1.))
        rows[1]['weight'] = np.full(4, 10.)
        result = ds.replay(panel, rows, support['trust'])
        self.assertEqual(result['risk'][0, 1, 0], rows[0]['activity'][1, 0])
        self.assertLess(result['risk'][0, 0, 0], .5)
        self.assertGreater(result['risk'][1, 0, 0], .5)

    def test_activity_excludes_fixed_and_dual_danger(self):
        code = np.array([[0, 1, 2, 3]])
        low, high = np.zeros_like(code), np.ones_like(code)
        before = dict(risk=low, only=low, removed=low)
        after = dict(risk=high, only=high, removed=low)
        for active, expected in [(True, [[0, 2]]), (False, [[0, 1], [0, 2], [0, 3]])]:
            flips = ds.changes(code, before, after, active)
            self.assertEqual(flips['gained_decisive'], expected)
            self.assertEqual(flips['legal_new'], [[0, 0]])

    def test_dual_replay_component_flips_and_tampered_archive(self):
        panel, models, support = fixture()
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            old, new = out/'old', out/'new'
            old.mkdir()
            new.mkdir()
            meta = dict(old_score=native(old, panel, models['old']),
                        score=native(new, panel, models['new']))
            fields = dict(member_mass=np.ones((4, 3)), effective=np.ones((4, 3)))
            votes = {k: [fields]*3 for k in ds.NATIVE}
            with patch.object(ds, 'inputs', return_value=({}, meta, panel)), \
                    patch.object(ds, 'read_arm', return_value=(models, support, votes)), \
                    patch.object(ds.rs, 'ARMS', ('hy',)), patch('builtins.print'):
                ds.main(out, None, new, None, old)
                result = json.loads((out/'done.json').read_bytes())
                flips = result['recoveries']['activity']['hy']
                self.assertEqual(flips['end_to_end']['gained_decisive'], [[0, 0]])
                self.assertEqual(flips['end_to_end']['lost_decisive'], [[2, 0]])
                self.assertEqual(flips['calibration_both']['legal_new'], [[1, 0]])
                self.assertEqual(flips['old']['match']['gained'], [[0, 0]])
                self.assertEqual(flips['old']['trust']['gained'], [])
                changes = result['paired']['stable']['hy']['end_to_end']['mean']['active_miss']
                self.assertEqual(changes['by_component']['gain'], [1, 0, 0, 0])
                self.assertEqual(changes['by_component']['loss'], [0, 0, 1, 0])
                with np.load(out/'cases.npz') as z:
                    self.assertIn('activity_hy_old_match_removed', z)
                    self.assertIn('stable_hy_new_trust_only', z)
                with np.load(new/'cases.npz') as z:
                    cases = dict(z)
                cases['stable_hy_rigid_removed'][0, 0, 0] = 1.
                np.savez(new/'cases.npz', **cases)
                with self.assertRaisesRegex(ValueError, 'native prediction replay'):
                    ds.main(out, None, new, None, old)

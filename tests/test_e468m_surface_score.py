import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from experiments.E4_68M_relations import surface_score as sc


def fixture():
    code = np.array([[2, 2, 3, 0], [0, 2, 1, 0], [0, 0, 1, 0]])
    contact = np.zeros_like(code, bool)
    contact[1, 3] = True
    panel = dict(code=code, contact=contact,
                 swap=np.array([[0, 0, 1, 0], [0, 0, 2, 0], [0, 1, 2, 1], [1, 1, 2, 1]]),
                 alt=np.array([[0, 1, 0, 3], [0, 2, 0, 3]]))
    local = np.full((*code.shape, 3), -1, np.int8)
    local[..., 0] = code >= 2
    local[..., 1] = 0
    return panel, local, local == 1


class SurfaceScore(unittest.TestCase):
    def test_two_hazards_need_two_decisive_sites_for_mixed_exact(self):
        panel, local, hit = fixture()
        hit[1, 1, 2] = True
        rows = sc.intervene(hit, np.ones(3, bool), local, False)
        metrics = sc.measurements(panel, rows, 'activity')
        counts = {}
        result = sc.summarize(metrics, counts)
        self.assertEqual(counts['triple_exact'], 3)
        self.assertEqual(counts['alt_both'], 1)
        self.assertEqual(result['mixed_exact'], 2)
        self.assertEqual(result['mixed_decisive'], 1)
        self.assertEqual(result['swap_both'], 4)
        self.assertEqual(result['swap_decisive'], 3)
        self.assertEqual(result['original_exact'], 1)
        self.assertEqual(result['active_decisive'], 2)

    def test_missing_is_not_quiet_or_repaired_and_fixed_alarm_survives(self):
        panel, local, hit = fixture()
        hit[1, 3, 1] = True
        before = sc.intervene(hit, np.ones(3, bool), local, False)
        hit[1] = False
        available = np.array([True, False, True])
        fixed = np.zeros_like(panel['code'], bool)
        fixed[1, 1] = True
        after = sc.intervene(hit, available, local, fixed)
        self.assertEqual(after['risk'][1].tolist(), [-1, 1, -1, -1])
        self.assertEqual(after['removed'][1, 1], 1)
        old = sc.measurements(panel, before, 'stable')
        new = sc.measurements(panel, after, 'stable')
        result = sc.summarize(new, {})
        self.assertEqual(result['missing']['false_contact'], 1)
        self.assertEqual(result['missing']['fixed_miss'], 1)
        self.assertEqual(result['missing']['mixed_exact'], 1)
        self.assertEqual(result['mixed_exact'], 1)
        self.assertEqual(result['active_decisive'], 2)
        self.assertEqual(sc.paired(new, old)['false_contact'], [0, 0])
        self.assertEqual(sc.paired(new, old)['active_decisive'], [0, 1])

    def test_invalid_coverage_and_legal_alarm(self):
        panel, local, hit = fixture()
        with self.assertRaisesRegex(ValueError, 'coverage'):
            sc.intervene(hit, np.zeros(3, bool), local, False)
        hit[1, 0, 2] = True
        hit[1, 3, 1] = True
        rows = sc.intervene(hit, np.ones(3, bool), local, False)
        metrics = sc.summarize(sc.measurements(panel, rows, 'activity'), {})
        self.assertEqual(metrics['false_free'], 1)
        self.assertEqual(metrics['false_contact'], 1)
        self.assertEqual(metrics['original_exact'], 0)
        self.assertEqual(metrics['original_swap_both'], 1)

    def test_three_seed_probability_average_precedes_threshold(self):
        p = np.broadcast_to(np.array([.4, .4, 1.])[:, None, None], (3, *sc.SHAPE))
        data = {'stable_hy_rigid_'+k: p for k in sc.READS}
        self.assertTrue(sc.archived(data, 'stable', 'rigid')['risk'].all())

    def test_full_synthetic_roster_and_case_pins(self):
        code = np.zeros((13, 3, 34), np.int64)
        code[:, 0, 0] = 2
        code[0, 0, 1:33] = 2
        code[0, 1, 1:10] = 2
        fixed = np.argwhere((code == 0).all(1))[:97]
        code[fixed[:, 0], :, fixed[:, 1]] = 1
        code[fixed[:14, 0], :, fixed[:14, 1]] = 3
        swap = []
        for group, triple in enumerate(code):
            h, j, a = np.where((triple[:, None] > 0) & (triple[None] == 0))
            swap.extend(zip(h+3*group, a, j+3*group, a))
        code = code.reshape(sc.SHAPE)
        contact = np.zeros_like(code, bool)
        contact.flat[np.flatnonzero(code == 0)[:4]] = True
        roster = dict(code=code, component=np.repeat(np.arange(13) % 11, 3),
                      fold=np.repeat(np.arange(13) % 4, 3), contact=contact, swap=np.array(swap))
        roster.update({k: np.empty((0, 4), int) for k in sc.rs.ROSTER if k not in roster})
        stable = np.broadcast_to((code % 2).astype(float), (3, *sc.SHAPE))
        local = np.full((*sc.SHAPE, sc.SIZE), -1, np.int8)
        local[..., 0] = code >= 2
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            fit, score, old, pairs = [out/name for name in ('fit', 'score', 'old', 'pairs')]
            for path in (fit, score, old, pairs):
                path.mkdir()
            np.savez_compressed(fit/'cases.npz', test__hit=local == 1, test__available=np.ones(39, bool))

            def receipt(path, **fields):
                fields['files'] = {'cases.npz': sc.digest(path/'cases.npz')}
                target = path/'done.json'
                target.write_text(json.dumps(fields))
                return sc.digest(target)

            receipt(fit, public=sc.witness_score.PUBLIC, density='new', methods=['test'])
            for path, mode in ((pairs, 'repeat'), (score, 'rigid'), (old, 'rigid')):
                controls = {f'{law}_hy_{mode}_{k}': np.zeros_like(stable)
                            for law in sc.rs.LAWS for k in sc.READS}
                if path == score:
                    controls.update({k.replace('_rigid_', '_point_'): np.ones_like(v)
                                     for k, v in controls.items()})
                np.savez_compressed(path/'cases.npz', **roster, **controls, stable=stable, local=local)
            pair_pin = receipt(pairs)
            methods = {law: dict(hy=dict(rigid=dict(mean=dict(micro=dict(active_miss=54))),
                                         point=dict(mean=dict(micro=dict(active_miss=0)))))
                       for law in sc.rs.LAWS}
            common = dict(claims='claims', static='static', pairs=pair_pin, script='script',
                          seeds=sc.rs.SEEDS, threshold=.5, components=list(range(11)),
                          pin='pin', order='order', methods=methods)
            old_pin = receipt(old, train='prior', **common)
            score_pin = receipt(score, train='new', **common)
            (out/'dependencies').write_text(''.join(
                f"{sc.digest(d/'done.json')}  {d/'done.json'}\n" for d in (fit, score, old, pairs)))
            with patch.multiple(sc, OLD_SCORE=old_pin, SCORE=score_pin), patch.object(sc.rs, 'PAIRS', pair_pin), \
                    patch('builtins.print'):
                sc.main(out, fit, score, old, pairs)
                result = json.loads((out/'done.json').read_bytes())
                self.assertEqual(result['methods']['stable']['test']['mixed_exact'], 45)
                self.assertEqual(result['controls']['stable']['m16c_point']['false_free'], 977)
                self.assertEqual(result['methods']['stable']['test']['triple_exact'], 442)
                self.assertEqual(result['paired']['activity']['test']['m16c']['active_miss'], [54, 0])
                with np.load(out/'cases.npz') as z:
                    self.assertIn('stable_test_removed', z)
                    self.assertIn('activity_m15d_risk', z)
                (fit/'cases.npz').write_bytes(b'altered')
                with self.assertRaisesRegex(ValueError, 'case hashes'):
                    sc.inputs(out, fit, score, old, pairs)

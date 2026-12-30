"""CPU geometry and evidence-boundary checks. No external input."""
import contextlib
import hashlib
import io
import json
import math
from pathlib import Path
import tempfile
import unittest

from experiments.E4_68L_evidence import controlled as c


class Controlled(unittest.TestCase):
    def test_two_independent_rails_and_continuous_sweep(self):
        for rail, sign in [('A', 1), ('B', -1)]:
            for t in (0., 1.5, 3., 7., 9.):
                self.assertEqual(c.position_mm(rail, rail, t), sign*(150+1000*min(t, 3)))
                self.assertEqual(c.position_mm(rail, '', t), sign*150)
        self.assertAlmostEqual(c.sweep(2, .15, c.ACTIONS['a'])[0], -.225)
        self.assertEqual(c.sweep(2, .15, c.ACTIONS['a'])[1], 5.)
        self.assertEqual(c.sweep(4, -.15, c.ACTIONS['a'])[1], 7.)
        self.assertAlmostEqual(c.sweep(2, .375, c.ACTIONS['a'])[0], 0.)
        self.assertEqual(c.state(-.001), 'CONTACT')
        self.assertEqual(c.state(.001), 'CONTACT')
        # First touch along a occurs strictly after the short stop ends.
        self.assertLess(1.5, 2-math.sqrt(.375**2-.15**2))
        self.assertAlmostEqual(c.sweep(2, .15, c.ACTIONS['stop'])[0],
                               math.hypot(.5, .15)-.375)
        base = dict(a='AB', b='A', c='B', d='', stop='')
        for action, end in c.ACTIONS.items():
            self.assertAlmostEqual(math.hypot(*end), 1.5 if action == 'stop' else 6.)
            for moved in ('', 'A', 'B', 'AB'):
                truth = c.score(moved, end)
                expected = set(base[action]) - set(moved)
                self.assertEqual({r for r, info in truth['sources'].items()
                                  if info['margin_m'] < -.001}, expected)
                self.assertEqual(truth['state'], 'PENETRATION' if expected else 'FREE')

    def test_mirrored_withdrawals_are_local(self):
        for moved, stale, released, unaffected in [('A', 'B', 'b', 'c'), ('B', 'A', 'c', 'b')]:
            packet = c.observe(moved, moved, 'visible')
            decisions = {a: c.update(packet, end) for a, end in reversed(c.ACTIONS.items())}
            self.assertEqual(packet, c.observe(moved, moved, 'visible'))
            joint = decisions['a']
            self.assertEqual(joint['history'], {'A': 'support', 'B': 'support'})
            self.assertEqual(joint['current'], {moved: 'clear', stale: 'unqueried'})
            self.assertEqual(joint['stale'], [stale])
            self.assertEqual(joint['withdrawn'], [moved])
            self.assertEqual(joint['warnings'],
                             {'keep': ['A', 'B'], 'global': [], 'scoped': [stale]})
            self.assertEqual(decisions[released]['warnings']['scoped'], [])
            self.assertEqual(decisions[unaffected]['warnings']['scoped'], [stale])
            self.assertFalse(any(d['authorized'] for d in decisions.values()))
            # With both moved the same permitted observation supports the
            # very same warning, despite a different scorer label.
            self.assertEqual(packet, c.observe('AB', moved, 'visible'))
            self.assertNotEqual(c.score(moved, c.ACTIONS['a'])['state'],
                                c.score('AB', c.ACTIONS['a'])['state'])

    def test_nonobservations_have_no_negative_evidence(self):
        for view in ('missing', 'occluded'):
            packet = c.observe('', 'A', view)
            for moved in ('A', 'B', 'AB'):
                self.assertEqual(packet, c.observe(moved, 'A', view))
            d = c.update(packet, c.ACTIONS['a'])
            self.assertEqual(d['current'], dict(A=view, B='unqueried'))
            self.assertEqual(d['withdrawn'], [])
            self.assertEqual(d['stale'], ['A', 'B'])
            self.assertFalse(d['authorized'])
        measured = c.scan(3150, 'visible')
        self.assertEqual(c.evidence(measured, 2, c.ACTIONS['d']), 'clear')
        self.assertEqual(c.evidence(measured, 2, (2., 3.)), 'unknown')
        measured['depth_mm'][55] = None
        self.assertEqual(c.evidence(measured, 2, c.ACTIONS['a']), 'missing')
        self.assertEqual(c.evidence(c.scan(375, 'visible'), 2, c.ACTIONS['a']), 'unknown')
        self.assertEqual(c.evidence(c.scan(150, 'visible'), 2, c.ACTIONS['c']), 'unknown')
        future = c.observe('AB', 'A', 'visible')
        future['current_s'] = 4.
        with self.assertRaisesRegex(ValueError, 'observation times'):
            c.update(future, c.ACTIONS['a'])

    def test_private_output_and_full_factorial_controls(self):
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            out = Path(directory)
            c.main(out)
            report = json.loads((out/'done.json').read_text())
            self.assertEqual(set(p.name for p in out.iterdir()),
                             {'observations.jsonl', 'scores.jsonl', 'done.json'})
            for name, count in [('observations.jsonl', 24), ('scores.jsonl', 120)]:
                path = out/name
                self.assertEqual(path.stat().st_mode & 0o777, 0o600)
                self.assertEqual(report['files'][name], dict(
                    rows=count, sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
                with self.assertRaises(FileExistsError):
                    c.private(path, [])
            with self.assertRaises(FileExistsError):
                c.main(out)
            observations = [json.loads(line) for line in (out/'observations.jsonl').read_text().splitlines()]
            self.assertEqual(len(observations), 24)
            self.assertTrue(all(set(p) == {'current_s', 'history_s', 'current', 'history'}
                                for p in observations))
            rows = [json.loads(line) for line in (out/'scores.jsonl').read_text().splitlines()]
            self.assertEqual(len(rows), 120)
            by_action = {}
            for r in rows:
                p = observations[r['observation_index']]
                self.assertEqual(r['shadow'], c.update(p, c.ACTIONS[r['action']]))
                key = tuple(r['moved']), r['action']
                self.assertEqual(by_action.setdefault(key, r['truth']), r['truth'])
            self.assertEqual(len(by_action), 20)
            self.assertEqual(report['all']['authorized'], 0)
            for view in ('missing', 'occluded'):
                self.assertEqual(report['by_view'][view]['withdrawals'], 0)
            visible = report['visible_by_movement']
            for rail in ('A', 'B'):
                self.assertEqual(visible[rail][rail]['global']['missed'], 1)
                self.assertEqual(visible[rail][rail]['scoped']['missed'], 0)
                self.assertEqual(visible['AB'][rail]['scoped']['false_alarms'], 2)


if __name__ == '__main__':
    unittest.main()

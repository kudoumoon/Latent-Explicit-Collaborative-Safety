import unittest

from experiments.E4_13_association import match, scene


class MatchTests(unittest.TestCase):
    def test_unsupported_assignment_is_unknown(self):
        rows = {side: dict(length=length, profile=[[] for _ in range(7)])
                for side, length in zip(match.SIDES, (1.18, .98))}
        a = match.assign(rows)
        self.assertEqual(a['feasible']['shape'], [0, 1])
        self.assertEqual(match.classify(rows, a, 'minus')['pred']['shape'], 'UNKNOWN')
        self.assertEqual(match.classify(rows, a, 'plus')['pred']['ends'], 'UNKNOWN')

    def test_exchange_and_query(self):
        rows = dict(plus=dict(length=1.18, profile=[[.24]]*4+[[.44]]*3),
                    minus=dict(length=.98, profile=[[.48]]*4+[[.22]]*3))
        a = match.assign(rows)
        for m in ('shape', 'ends', 'profile'):
            self.assertEqual(a['feasible'][m], [1])
            self.assertEqual(match.classify(rows, a, 'minus')['pred'][m], 'PENETRATION')
            self.assertEqual(match.classify(rows, a, 'plus')['pred'][m], 'FREE')

    def test_measurement_contract(self):
        frames = scene.render(scene.generate(987, '0111'))
        mem, _ = match.write(frames)
        data = match.extract(frames)
        assigned = match.assign(data)
        before = mem.digest()
        for p in scene.paths().values():
            row, _ = match.read(mem, data, assigned, p)
            self.assertEqual(row['pred']['shape'], 'UNKNOWN')
        self.assertEqual(mem.digest(), before)

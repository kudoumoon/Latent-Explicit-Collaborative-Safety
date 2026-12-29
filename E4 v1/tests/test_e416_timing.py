from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest

from experiments.E4_16_timing import predict, run, scene


class TimedQueryTests(unittest.TestCase):
    def test_read_only_and_unobservable_braking(self):
        with tempfile.TemporaryDirectory() as d:
            paths = scene.paths()
            shared = {}
            for w in ('0010', '0011'):
                output = StringIO()
                run.experiment(Path(d), scene.generate(8811, w), paths, StringIO(), output)
                rows = [json.loads(s) for s in output.getvalue().splitlines()]
                self.assertEqual(rows[0]['v3'], rows[1]['v3'])
                for r in rows:
                    entry = (r['prefix'], r['pred'], r['v3'])
                    self.assertEqual(shared.setdefault(r['cid'], entry), entry)
                self.assertEqual(rows[0]['truth'], 'FREE' if w[-1] == '1' else 'PENETRATION')
                self.assertEqual(rows[0]['evidence']['at_peak'], int(w[-1] == '0'))
                self.assertEqual(rows[0]['pred']['quadratic'], 'PENETRATION')
                self.assertEqual(rows[0]['pred']['swapped'], 'FREE')
                self.assertEqual(rows[0]['pred']['agreement'], 'UNKNOWN')

    def test_template_sees_only_the_sixth_index(self):
        data, _ = predict.index(scene.render(scene.generate(8812, '1000')))
        full = predict.fit(data, scene.X0)
        masked = [[0, None, None] for _ in data]
        masked[6] = data[6]
        one = predict.fit(masked, scene.X0)
        self.assertEqual(full['template'], one['template'])
        self.assertIsNone(one['three'])
        self.assertIsNone(one['quadratic'])
        self.assertIsNotNone(one['template'])

    def test_no_points_never_fill_in_geometry(self):
        track, _ = predict.index(scene.render(scene.generate(8813, 'empty')))
        self.assertTrue(all(x is None for x in predict.fit(track, scene.X0).values()))

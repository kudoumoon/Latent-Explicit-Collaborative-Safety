"""C5 reference labels with synthetic prior scores and support for unit tests."""
import csv
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from experiments.E4_68A_relation import contrast, placebo


class Placebo(unittest.TestCase):
    def setUp(self):
        source = Path(__file__).resolve().parents[1]/'docs/goal/E4_67C26/requests.csv'
        self.truth = np.full(contrast.SHAPE, '', dtype='<U11')
        with source.open() as f:
            for row in csv.DictReader(f):
                if row['mode'] == 'self':
                    j = contrast.METRES.index(float(row['length']))
                    self.truth[int(row['history']), int(row['side']), j] = row['truth']
        self.ids = np.tile(np.arange(18).reshape(2, 9), (168, 1, 1))
        self.counts = np.zeros((*contrast.SHAPE, 9), dtype=int)
        self.counts[..., 2] = self.truth == 'PENETRATION'
        self.p = np.full(contrast.SHAPE, .25)
        self.model = dict(risk=self.p, site=self.counts.astype(float))

    def test_denominators_trace_and_threshold(self):
        self.p[6, 1, 1] = .5
        self.p[5, 0, 1] = .75
        self.model['site'][5, 0, 1, 0] = 2
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            args = (out, {'example': self.model}, self.ids, self.counts, self.truth.reshape(168, 6))
            report, pins = placebo.run(*args)
            json.dumps(report, allow_nan=False)
            model = report['models']['example']
            self.assertEqual(model['new'], dict(n=36, increased=1, crossed_up=1, crossed_down=0,
                                               any_control_flip=0, selective=1, hit=36,
                                               selective_hit=1))
            self.assertEqual(model['already']['n'], 12)
            self.assertEqual(model['already']['selective_hit'], 0)
            file = out/'placebo.csv'
            self.assertEqual(pins, {file.name: hashlib.sha256(file.read_bytes()).hexdigest()})
            with file.open() as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 48)
            self.assertEqual(rows[1]['tile'], '11')
            self.assertEqual(sum(r['move_truth_04'] == 'CONTACT' for r in rows), 4)
            with self.assertRaises(FileExistsError):
                placebo.run(*args)

    def test_strict_controls_and_negative_changes(self):
        self.p[6, 1, 1] = .5
        for history, side, lengths in [(6, 1, (0, 2)), (6, 0, range(3)), (4, 1, range(3))]:
            for j in lengths:
                with self.subTest(history=history, side=side, length=j):
                    self.p[history, side, j] = 0.
                    args = ('x', self.model, self.ids, self.counts, self.truth)
                    self.assertEqual(list(placebo.paired_rows(*args))[1]['selective'], 0)
                    self.p[history, side, j] = .75
                    self.assertEqual(list(placebo.paired_rows(*args))[1]['control_flips'], 1)
                    self.p[history, side, j] = .25

    def test_bad_color_control_and_invalid_prior_fail(self):
        args = ('x', self.model, self.ids, self.counts, self.truth)
        self.truth[4, 1, 0] = 'CONTACT'
        with self.assertRaises(ValueError):
            list(placebo.paired_rows(*args))
        self.truth[4, 1, 0] = 'FREE'
        self.p[4, 1, 1] = np.nan
        with self.assertRaises(ValueError):
            list(placebo.paired_rows(*args))

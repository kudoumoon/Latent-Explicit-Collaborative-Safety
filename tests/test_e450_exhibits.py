"""Only synthetic fixtures exercise the presentation layer here."""
from copy import deepcopy
import unittest

from scripts.report_e450 import cases, percentage, tables, validate
from experiments.E4_50_write_order.stats import index_rows, summarize
from test_e450_statistics import panel


class ReviewExhibits(unittest.TestCase):
    def test_report_checks_declared_margins_and_contains_every_request(self):
        scores, noise = panel()
        result = summarize(scores, noise)[0]
        rows = cases(index_rows(scores))
        effect, change = validate(rows, result)
        self.assertEqual(effect.shape, (12, 8))
        self.assertEqual(int(change.sum()), 48)
        self.assertEqual((rows[0]["world"], rows[-1]["world"]), ("O", "B"))
        self.assertEqual((rows[0]["side"], rows[-1]["side"]), ("left", "right"))
        body = "\n".join(tables(result, rows))
        self.assertIn("去 41510", body)
        self.assertIn("41512", body)
        self.assertEqual(percentage(None), "无定义")
        one = deepcopy(rows)
        one[0]["local_mse_reduction"] += .1
        with self.assertRaisesRegex(ValueError, "layout means"):
            validate(one, result)
        with self.assertRaisesRegex(ValueError, "review grid"):
            validate(rows[:-1], result)
        two = deepcopy(rows)
        two[1]["direction_credit_change"] += .5
        with self.assertRaisesRegex(ValueError, "transition census"):
            validate(two, result)

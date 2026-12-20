"""Independent unit cases for the E4.38 export checker. No model outputs."""
import unittest

from scripts.check_e438 import diagnostics, metadata, validate_attention


def record(arm, zero):
    return dict(arm=arm, world="L", seconds=3., alias=None,
                attention=dict(zero=zero, targets=2, nonzero=100, total=8192, changed_rows=1,
                               mass_range=[.2, .6], mean_mass=.4,
                               mass_per_head=[[.2]*16, [.6]*16], fp64_max=[0., 0., 0.],
                               delta_rms=.05, rounded_rms=.049))


class ExportTests(unittest.TestCase):
    def test_precommitted_inputs(self):
        ops, native, _, first, final, prompt = metadata()
        self.assertEqual((len(ops), len(native), len(first), len(final)), (192,)*4)
        self.assertEqual(set(first), set(final))
        self.assertEqual(len(prompt), 2)
        self.assertEqual(sum(op["alias"] is not None for op in ops.values()), 39)

    def test_zero_strength_proposals_are_not_edits(self):
        native = record("native", True)
        indexed = record("indexed", False)
        validate_attention(native, 2, True)
        validate_attention(indexed, 2, False)
        stats = diagnostics([native, indexed,
                             dict(arm="indexed", world="O", alias="native")])
        self.assertEqual(stats["native"]["all"]["applied_nonzero"], 0)
        self.assertEqual(stats["native"]["all"]["proposed_nonzero"], 100)
        self.assertEqual(stats["indexed"]["all"]["applied_nonzero"], 100)
        self.assertEqual(stats["indexed"]["all"]["seconds"], 3.)
        self.assertEqual(stats["indexed"]["open"]["aliases"]["native"], 1)
        self.assertIsNone(stats["indexed"]["open"]["median_seconds"])

    def test_damaged_attention_rejected(self):
        for field, value in (("zero", True), ("total", 123), ("changed_rows", 0),
                             ("mass_per_head", [[.4]*16]), ("mass_range", [0., .1]),
                             ("rounded_rms", float("nan")), ("fp64_max", [0., 0.])):
            row = record("uniform", False)
            row["attention"][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                validate_attention(row, 2, False)
        validate_attention(dict(attention=dict(zero=True, targets=0, total=0, nonzero=0)), 0, True)

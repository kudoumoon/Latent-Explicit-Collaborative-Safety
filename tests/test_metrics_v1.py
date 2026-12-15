"""Synthetic public tables only. No rendering or experimental records."""
from contextlib import redirect_stdout
import csv
import io
import json
from unittest import TestCase, mock

import numpy as np

from experiments.E2_08_memory import metrics


def _event(arm, seed="1", scene="a", tick="1"):
    return dict(arm=arm, seed=seed, scene=scene, tick=tick,
                stratum="stress" if scene == "blind" else "normal",
                update_ns="100", input_bytes="300", payload="13", temp_bytes="24")


def _row(event, cid, ref, decision, gap="", physical=""):
    row = {k: event[k] for k in ("arm", "seed", "scene", "tick", "stratum")}
    return dict(row, cid=str(cid), ref=str(ref), decision=decision, gap=str(gap),
                physical=physical, query_ns=str(10 * cid))


def _example():
    rows, events = [], []
    for arm in ("base", "alt"):
        a = _event(arm)
        b = _event(arm, scene="blind")
        events.extend([a, b, dict(b, tick="0", update_ns="500", payload="20", temp_bytes="17")])
        base = arm == "base"
        rows.extend([
            _row(a, 1, "-0.012", "PASS" if base else "UNKNOWN"),
            _row(a, 2, "-0.013", "REJECT" if base else "PASS",
                 "-0.006" if base else ".007", "PENETRATION" if base else "FREE"),
            _row(a, 3, "-0.001", "PASS", ".004", "FREE"),
            _row(a, 4, "0.001", "UNKNOWN", "0", "CONTACT"),
            _row(a, 5, ".002", "UNKNOWN" if base else "PASS", ".002", "FREE"),
            _row(b, 6, "-.004", "UNKNOWN" if base else "REJECT", "-.008", "PENETRATION"),
            _row(b, 7, "0", "PASS" if base else "UNKNOWN", "0", "CONTACT"),
        ])
    return rows, events


class MetricsTests(TestCase):
    def test_boundaries_unknown_and_contact(self):
        report = metrics.compute(*_example())
        alt = report["arms"]["alt"]
        self.assertEqual(report["bootstrap"]["clusters"], dict(overall=1, normal=1, stress=1))
        expected = dict(miss=(1, 3), critical_miss=(0, 2), pass_risk=(1, 3),
                        false_stop=(2, 4), coverage=(3, 7), determined=(4, 7),
                        contact_recognition=(2, 3), contact_pass=(1, 3), unknown=(3, 7))
        for name, (num, den) in expected.items():
            self.assertEqual(alt["overall"][name], dict(num=num, den=den, rate=num / den))
        self.assertEqual(alt["overall"]["confusion"]["CONTACT"],
                         dict(FREE=1, CONTACT=2, PENETRATION=0, MISSING=0))
        self.assertEqual(alt["overall"]["confusion"]["PENETRATION"]["MISSING"], 1)
        self.assertEqual(alt["stress"]["pass_risk"], dict(num=0, den=0, rate=None))
        self.assertEqual(alt["normal"]["n"], 5)
        self.assertEqual(alt["stress"]["n"], 2)
        self.assertEqual(alt["stress"]["false_stop"]["num"], 1)
        json.dumps(report, allow_nan=False)

    def test_costs_count_unqueried_ticks_and_gap_sign(self):
        alt = metrics.compute(*_example())["arms"]["alt"]["overall"]
        self.assertEqual(alt["updates"], 3)
        self.assertEqual(alt["query_ns"], dict(p50=40, p95=67))
        self.assertAlmostEqual(alt["update_ns"]["p95"], 460)
        self.assertEqual(alt["input_bytes"], 900)
        self.assertEqual(alt["peak_payload_bytes"], 20)
        self.assertEqual(alt["peak_temp_bytes"], 24)
        error = alt["gap_error_m"]
        self.assertEqual((error["missing"], error["n"]), (1, 6))
        self.assertAlmostEqual(error["mean"], (.020 + .005 - .001 - .004) / 6)
        self.assertAlmostEqual(error["absolute"]["max"], .020)
        self.assertAlmostEqual(error["absolute"]["p95"], .01625)
        self.assertLess(error["p5"], 0.)

    def test_pair_transitions_and_order(self):
        rows, events = _example()
        report = metrics.compute(rows, events)
        self.assertEqual(report, metrics.compute(rows[::-1], events[::-1]))
        pair = report["paired"]["alt"]["overall"]
        for name in ("miss", "false_stop"):
            self.assertEqual(pair[name]["added"], 1)
            self.assertEqual(pair[name]["recovered"], 1)
            self.assertEqual(pair[name]["delta"], 0)
        self.assertEqual(pair["miss"]["recovered_to_unknown"], 1)
        self.assertEqual(pair["critical_miss"]["delta"], -.5)
        self.assertEqual(pair["coverage"]["gained"], 2)
        self.assertEqual(pair["coverage"]["lost"], 2)
        reverse = metrics.compute(rows, events, baseline="alt")["paired"]["base"]
        self.assertEqual(reverse["overall"]["critical_miss"]["delta"], .5)

    def test_bootstrap_pools_seed_counts_before_division(self):
        rows, events = [], []
        for arm in ("base", "alt"):
            # First seed contributes 3 misses removed over two scenes.
            # Second contributes one new miss outside the critical band.
            for seed, scene, n in (("1", "a", 2), ("1", "b", 1), ("2", "c", 1)):
                event = _event(arm, seed=seed, scene=scene)
                events.append(event)
                for cid in range(n):
                    ref = "-.004" if seed == "1" else "-.015"
                    decision = "PASS" if (seed == "1") == (arm == "base") else "UNKNOWN"
                    rows.append(_row(event, cid, ref, decision))
        report = metrics.compute(rows, events, resamples=100)
        self.assertEqual(report["bootstrap"]["clusters"]["normal"], 2)
        paired = report["paired"]["alt"]["normal"]
        self.assertEqual(paired["miss"]["delta"], -.5)
        self.assertEqual(paired["coverage"]["delta"], -.5)
        self.assertEqual(paired["miss"]["ci95"], [-1, 1])
        self.assertTrue(paired["miss"]["fewer_than_20"])
        draws = np.random.default_rng(280913).integers(2, size=(100, 2))
        expected_empty = int((draws.sum(axis=1) == 2).sum())
        critical = paired["critical_miss"]
        self.assertEqual(critical["zero_denominator"], expected_empty)
        self.assertEqual(critical["contributing_seeds"], 1)
        self.assertEqual(critical["ci95"], [-1, -1])
        self.assertIsNone(paired["false_stop"]["delta"])
        self.assertIsNone(paired["false_stop"]["ci95"])
        self.assertEqual(paired["false_stop"]["zero_denominator"], 100)
        stress = report["arms"]["alt"]["stress"]
        self.assertIsNone(stress["query_ns"]["p50"])
        self.assertIsNone(stress["peak_temp_bytes"])
        self.assertIsNone(report["arms"]["alt"]["overall"]["gap_error_m"]["mean"])
        self.assertIsNone(report["paired"]["alt"]["stress"]["coverage"]["ci95"])

    def test_missing_duplicate_malformed_or_unpaired(self):
        rows, events = _example()
        for r, e in (([], []), (rows[:-1], events), (rows, events[:-1]),
                     (rows + rows[:1], events), (rows, events + events[:1])):
            with self.assertRaises(ValueError):
                metrics.compute(r, e)
        for table, key, value in [
                (rows, "decision", ""), (rows, "decision", "OK"), (rows, "gap", "NaN"),
                (rows, "physical", "UNKNOWN"), (rows, "ref", "-inf"), (rows, "ref", "0.5"),
                (rows, "ref", ""), (rows, "cid", ""), (rows, "query_ns", "-1"),
                (events, "stratum", "stress"), (events, "stratum", "unknown"),
                (events, "payload", "1.4"), (events, "input_bytes", "inf"),
                (events, "update_ns", ""), (events, "temp_bytes", "-5")]:
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                with mock.patch.dict(table[0], {key: value}):
                    metrics.compute(rows, events)
        for field in ("ref", "gap", "physical", "seed", "scene", "tick", "arm"):
            with self.subTest(field=field), self.assertRaises(ValueError):
                metrics.compute([{k: v for k, v in rows[0].items() if k != field}, *rows[1:]], events)
        with self.assertRaises(ValueError):
            metrics.compute(rows, events, resamples=0)

    def test_cli_in_memory_csv_round_trip(self):
        def stream(table):
            f = io.StringIO()
            writer = csv.DictWriter(f, fieldnames=list(table[0]))
            writer.writeheader()
            writer.writerows(table)
            f.seek(0)
            return f

        rows, events = _example()
        output = io.StringIO()
        with mock.patch("sys.argv", ["metrics.py", "r.csv", "e.csv", "--resamples", "17"]), \
                mock.patch("builtins.open", side_effect=[stream(rows), stream(events)]), \
                redirect_stdout(output):
            metrics.main()
        self.assertEqual(json.loads(output.getvalue()), metrics.compute(rows, events, resamples=17))

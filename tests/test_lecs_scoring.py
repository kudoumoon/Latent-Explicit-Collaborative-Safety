from dataclasses import asdict, replace
import json
from pathlib import Path
import tempfile
import unittest

from wms.study.episodes import Episode, Execution, score_episodes
from wms.study.evaluation import Case, Outcome, paired
from wms.study.reporting import external, score
from scripts.study_score import matrix


def cases():
    return [Case(str(i), "mother", "room", str(i//2), str(i%2), 400,
                 t, "PASS", 100, sites) for i, (t, sites) in enumerate([
                     ("PENETRATION", ("L", "M")), ("FREE", ()),
                     ("CONTACT", None), ("PENETRATION", ("R",))])]


def results():
    return [Outcome(str(i), label, v, 1, "OK", delay, p, chosen)
            for label in ("base", "test")
            for i, (v, delay, p, chosen) in enumerate([
                ("REJECT" if label == "test" else "PASS", 20, .9, ("M",)),
                ("PASS", 100, .1, ()), ("PASS", 80, .3, ()), ("REJECT", 90, .8, ("A",))])]


CAPS = {"base": 1, "test": 2}


class EvaluationTests(unittest.TestCase):
    def test_scoring_and_missing_site_denominator(self):
        table = score(cases(), results(), CAPS, "base", 20, 5)
        row = table["test"]
        self.assertEqual(row["summary"]["rates"]["PENETRATION/PASS"], 0.)
        self.assertEqual(row["summary"]["latency_p95"], 100)
        self.assertEqual(row["summary"]["latency_median"], 85)
        self.assertEqual(row["paired"]["deltas"]["danger_pass"]["delta"], -.5)
        self.assertEqual(row["paired"]["deltas"]["danger_pass"]["note"], "insufficient_clusters")
        self.assertEqual(row["reversals"]["both_correct"], 1)
        self.assertEqual(row["readout"]["site_recall"], .5)
        self.assertEqual(row["readout"]["counts"]["unlabeled"], 1)
        self.assertEqual(row["readout"]["counts"]["no_valid_site"], 1)
        self.assertEqual(row["readout"]["pairs"]["same_history_equal_length"]["wins"], 2)
        self.assertEqual(row["readout"]["pairs"]["same_motion"]["wins"], 2)
        self.assertAlmostEqual(row["readout"]["brier"], .0375)
        self.assertEqual(row["calibration"]["auc"], 1.)

    def test_pair_and_budget_integrity(self):
        c, r = cases(), results()
        for panel, rows in [(c, r[1:]), (c, r+r[:1]), (c+c[:1], r),
                            (c, [replace(r[0], costs=2), *r[1:]]),
                            (c, [replace(r[0], request="new"), *r[1:]]),
                            (c, [replace(r[0], elapsed_ms=101), *r[1:]]),
                            ([replace(c[0], cluster="duplicate"), *c[1:]], r),
                            ([replace(c[0], distance_mm=500), *c[1:]], r)]:
            with self.assertRaises(ValueError):
                paired(panel, rows, CAPS)
        with self.assertRaises(ValueError):
            replace(r[0], status="TIMEOUT")
        with self.assertRaises(ValueError):
            replace(r[0], probability=float("nan"))
        with self.assertRaises(ValueError):
            replace(r[0], ranked=("x", "x"))

    def test_keep_failures_and_clock_absence(self):
        r = results()
        r[0] = replace(r[0], status="TIMEOUT", decision="UNKNOWN", elapsed_ms=110)
        r[1] = replace(r[1], status="FAILED", decision="UNKNOWN")
        base = score(cases(), r, CAPS, "base", 15, 1)["base"]
        self.assertEqual(base["summary"]["counts"]["UNKNOWN"], 2)
        self.assertEqual(base["summary"]["counts"]["FAILED"], 1)
        self.assertEqual(base["summary"]["counts"]["TIMEOUT"], 1)
        self.assertEqual(base["summary"]["n"], 4)
        self.assertEqual(base["readout"]["scored"], 2)
        self.assertEqual(base["excluded_incomplete_outputs"], 2)
        r = [replace(x, elapsed_ms=None, probability=None, ranked=None) for x in results()]
        q = [replace(c, deadline_ms=None) for c in cases()]
        row = score(q, r, CAPS, "base", 20, 1)["test"]
        self.assertIsNone(row["paired"]["deltas"]["timeout"]["delta"])
        self.assertIsNone(row["calibration"]["auc"])
        self.assertIsNone(row["readout"]["brier"])

    def test_cluster_bootstrap_and_zero_denominators(self):
        c = [replace(item, cluster=str(i), scene=str(i), truth="FREE")
             for i, item in enumerate(cases())]
        a = score(c, results(), CAPS, "base", 100, 123)
        b = score(list(reversed(c)), list(reversed(results())), CAPS, "base", 100, 123)
        self.assertEqual(a["test"]["paired"], b["test"]["paired"])
        d = a["test"]["paired"]["deltas"]
        self.assertEqual(d["danger_pass"]["note"], "no_denominator")
        self.assertEqual(d["contact_reject"]["valid_draws"], 0)
        self.assertEqual(d["cost"]["note"], "degenerate")
        self.assertTrue(d["free_pass"]["ci95"][0] <= -.25 <= d["free_pass"]["ci95"][1])
        self.assertIsNone(a["test"]["summary"]["rates"]["CONTACT/PASS"])

    def test_forks_and_failure_accounting(self):
        e = Episode("1", "g", "snapshot", "schedule", "continue", 600, True, 1000)
        row = Execution("1", "base", "snapshot", "schedule", "continue", "a", 600, 990,
                        None, False, 450, 500, False, "OK", 1)
        other = replace(row, arm="test", first_penetration_ms=790, trace_id="b",
                        evidence_ready_ms=501)
        a = score_episodes([e], [row, other], CAPS, baseline="base", draws=30)
        self.assertEqual(a["base"]["completed"], 1)
        self.assertEqual(a["test"]["completed"], 0)
        self.assertEqual(a["test"]["observed_penetration"], 1)
        self.assertEqual(a["test"]["progress_lower_bound"], 0.)
        self.assertEqual(a["test"]["on_time"], 0)
        for bad in [replace(other, trace_id="a"), replace(other, start_snapshot="other"),
                    replace(other, original_movement="sidestep"), replace(other, elapsed_ms=1001)]:
            with self.assertRaises(ValueError):
                score_episodes([e], [row, bad], CAPS, baseline="base", draws=30)

    def test_external_inputs_and_main_lock(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            cfg, a, b, out = [root/x for x in ("config", "assignments", "outputs", "result")]
            a.write_text("".join(json.dumps(asdict(x))+"\n" for x in cases()))
            b.write_text("".join(json.dumps(asdict(x))+"\n" for x in results()))
            settings = dict(mode="development", task="single_original_request", unit="tile",
                            caps=CAPS, baseline="base", draws=50, seed=101)
            cfg.write_text(json.dumps(settings))
            external(cfg, a, b, out)
            self.assertTrue((out/"counts.csv").is_file())
            with self.assertRaises(FileExistsError):
                external(cfg, a, b, out)
            settings["mode"] = "official"
            cfg.write_text(json.dumps(settings))
            with self.assertRaises(ValueError):
                external(cfg, a, b, root/"holdout")
            self.assertFalse((root/"holdout").exists())
            self.assertEqual(len(matrix()), 32)

    def test_executed_censoring_and_clock(self):
        e = Episode("1", "g", "snapshot", "schedule", "continue", 600, True, 1000)
        r = Execution("1", "method", "snapshot", "schedule", "continue", "trace", 200,
                      800, None, False, 590, 600, False, "FAILED", 1)
        def one(panel=(e,), rows=(r,), reference="method"):
            return score_episodes(panel, rows, {"method": 1}, baseline=reference, draws=10)
        table = one()["method"]
        self.assertEqual((table["observed_penetration"], table["possible_penetration"],
                          table["censored"], table["on_time"]), (0, 1, 1, 0))
        self.assertEqual(table["paired"]["n_clusters"], 1)
        with self.assertRaises(ValueError):
            one(rows=[replace(r, first_penetration_ms=580)])
        with self.assertRaises(ValueError):
            one(reference="absent")
        with self.assertRaises(ValueError):
            one(panel=[e, replace(e, key="2")])
        with self.assertRaises(ValueError):
            one(panel=[e, replace(e, key="2", cluster="other", original_movement="other")])

    def test_two_sided_censoring_bounds(self):
        e = Episode("1", "g", "snapshot", "schedule", "continue", 600, False, 1000)
        row = Execution("1", "base", "snapshot", "schedule", "continue", "a", 50, 1050,
                        None, False, None, None, False, "FAILED", 1)
        other = replace(row, arm="test", trace_id="b")
        for a, b, expected in [(row, other, [-1., 1.]),
                               (replace(row, first_penetration_ms=400), other, [-1., 0.]),
                               (row, replace(other, first_penetration_ms=580), [0., 1.])]:
            q = score_episodes([e], [a, b], CAPS, baseline="base", draws=10)
            field = "penetration_delta_identified_range"
            self.assertEqual(q["test"]["paired"][field], expected)
            self.assertEqual(q["base"]["paired"][field], [0., 0.])
            self.assertEqual(q["test"]["deadline_miss"], 1)

    def test_guardrails_and_ambiguous_json(self):
        from wms.study.reporting import strict_json
        for raw in ('{"request": "x","request": "y"}', '{"f":NaN}', '{"p":1e999}'):
            with self.assertRaises(ValueError):
                strict_json(raw)
        rows = results()
        rows[5] = replace(rows[5], decision="REJECT")
        rows[6] = replace(rows[6], decision="UNKNOWN", status="FAILED", elapsed_ms=400)
        m = score(cases(), rows, CAPS, "base", 10, 10)["test"]["paired"]["deltas"]
        for key, val in {"free_reject": 1., "legal_unknown": .5, "legal_reject": .5,
                         "deadline_miss": .25, "timeout": 0}.items():
            self.assertEqual(m[key]["delta"], val)
            self.assertEqual(m[key]["net_nonzero_clusters"], int(bool(val)))

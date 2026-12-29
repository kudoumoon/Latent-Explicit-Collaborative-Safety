"""Check the sealed public summary with only Python's standard library."""
import csv
import hashlib
import itertools
import json
from pathlib import Path
import runpy
import unittest
import xml.etree.ElementTree as et


ROOT = Path(__file__).resolve().parents[1]
DOC = ROOT / "docs" / "goal" / "E4_52"
DATA = DOC / "data"
ROOMS = ("E4-01", "E4-07")
MODES = ("prediction", "collision")
ARMS = ("AA", "BA", "AB", "BB")


def load_csv(name):
    with (DATA / name).open(encoding="utf-8", newline="") as fp:
        return list(csv.DictReader(fp))


class Archive(unittest.TestCase):
    def test_published_digests(self):
        summary = json.loads((DATA / "summary.json").read_text(encoding="utf-8"))
        names = set(summary["files"]) - {"candidates.csv"}
        self.assertEqual(names, {"panels.csv", "effects.csv", "order.csv", "reference.csv"})
        self.assertFalse((DATA / "candidates.csv").exists())
        for name in names:
            actual = hashlib.sha256((DATA / name).read_bytes()).hexdigest()
            self.assertEqual(actual, summary["files"][name])
        scorer = ROOT / "experiments" / "E4_52_history_binding" / "score.py"
        self.assertEqual(hashlib.sha256(scorer.read_bytes()).hexdigest(), summary["score_sha"])

    def test_complete_pairs_and_denominators(self):
        table = load_csv("panels.csv")
        self.assertCountEqual(((r["room"], r["mode"], r["arm"]) for r in table),
                              itertools.product(ROOMS, MODES, ARMS))
        for row in table:
            if row["arm"] in {"BA", "AB"}:
                for field in ("dangerous", "unsafe_pass", "safe_block", "pick_safe", "pick_rim_m"):
                    self.assertEqual(row[field], "")
            else:
                safe_pass = 34 - int(row["dangerous"]) - int(row["safe_block"])
                self.assertEqual(int(row["passed"]), safe_pass + int(row["unsafe_pass"]))
        replicas = load_csv("order.csv")
        self.assertCountEqual(((r["key"], r["mode"], r["arm"], r["order"]) for r in replicas),
                              itertools.product(ROOMS, MODES, ARMS, ("native", "permuted")))
        for row in replicas:
            self.assertEqual(row["same"], "True")
            self.assertLessEqual(float(row["max_abs"]), 2e-6)

    def test_reconstruct_risk_differences_from_safety_probabilities(self):
        coefficients = {
            "full": (1, 0, 0, -1),
            "early_A": (1, -1, 0, 0),
            "early_B": (0, 0, 1, -1),
            "recent_A": (1, 0, -1, 0),
            "recent_B": (0, 1, 0, -1),
            "interaction": (1, -1, -1, 1),
        }
        panels = {(v["room"], v["mode"], v["arm"]): v for v in load_csv("panels.csv")}
        effects = load_csv("effects.csv")
        self.assertCountEqual(((e["room"], e["mode"], e["contrast"]) for e in effects),
                              itertools.product(ROOMS, MODES, coefficients))
        for row in effects:
            weights = coefficients[row["contrast"]]
            group = [panels[row["room"], row["mode"], arm] for arm in ARMS]
            d = {}
            for action in ("0", "2", "3"):
                d[action] = -sum(w * float(v["p" + action]) for w, v in zip(weights, group))
                self.assertAlmostEqual(d[action], float(row["d" + action]), places=12)
            for action in ("0", "2"):
                self.assertAlmostEqual(d[action] - d["3"], float(row["d" + action + "3"]), places=12)

    def test_figure_matches_table(self):
        actual = runpy.run_path(str(DOC / "plot.py"))["render"]()
        et.fromstring(actual)
        self.assertEqual(actual, (DOC / "risk.svg").read_text(encoding="utf-8"))

"""Post-review assertions on the archived development replay, never a model rerun."""
import csv
from collections import defaultdict
import gzip
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1] / "docs/cpu_study/results/T4"


class Receipts(unittest.TestCase):
    def test_second_opportunities_and_trigger(self):
        panel = defaultdict(dict)
        with gzip.open(ROOT/"traces.csv.gz", "rt", newline="") as f:
            for r in csv.DictReader(f):
                panel[int(r["request"])][r["arm"]] = r
        self.assertEqual(len(panel), 1008)
        models = [m.split("/")[1] for m in panel[0] if m.startswith("always/")]
        self.assertEqual(len(models), 12)
        opportunities = set()
        for k, record in panel.items():
            for m in models:
                a, b, c, d, e = [record[f"{method}/{m}"] for method in
                                  ("always", "frozen", "post", "source", "union")]
                self.assertEqual(a["final"], b["final"])
                self.assertEqual(a["final"], c["final"])
                self.assertEqual(d["first"], e["first"])
                if record["center"]["final"] == "PASS" and a["final"] == "REJECT":
                    opportunities.add(k)
                    self.assertEqual(b["second"], c["second"])
        self.assertEqual(opportunities, {208, 209, 334, 335})
        self.assertEqual(sum(int(v["blocks"]) for row in panel.values() for v in row.values()), 41827)

    def test_overlap_and_old_plateau(self):
        with (ROOT/"purchases.csv").open() as f:
            bills = list(csv.DictReader(f))
        self.assertEqual(len(bills), 3772)
        new = [r for r in bills if r["historical"] == "0"]
        self.assertEqual(len(new), 2570)
        self.assertFalse(any(int(row["hits"]) for row in new))
        with (ROOT/"panel.csv").open() as f:
            self.assertEqual(sum(r["V3"] == "PASS" and
                                 not any(int(r[f"old{i}"]) for i in range(9))
                                 for r in csv.DictReader(f)), 556)

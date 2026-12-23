"""Reviewer-requested cross-counts. These are descriptive and post hoc."""
from collections import Counter
from math import exp
import csv
from pathlib import Path

with (Path(__file__).parent / "data" / "cases.csv").open() as f:
    rows = list(csv.DictReader(f))
for target in ("onset", "block"):
    x = [r for r in rows if int(r[target])]
    counts = Counter((float(r["WP_z"]) >= 0., float(r["WP_gap"]) < -.001) for r in x)
    print(target, len(x), "alarm/hit", counts[True, True], "alarm/miss", counts[True, False],
          "silent/hit", counts[False, True], "silent/miss", counts[False, False])
for state, end in [("UU", "0.6"), ("UV", "0.8")]:
    r, = [r for r in rows if (r["panel"], r["layout"], r["state"], r["path"], r["end_m"])
          == ("warp", "455101", state, "U", end)]
    print(state, end, "WP score", 1/(1+exp(-float(r["WP_z"]))),
          "W gap", r["W_gap"], "WP gap", r["WP_gap"], "V3", r["v3"])

"""Independent closed-form check of every predeclared half-space case."""
from collections import Counter, defaultdict
import csv
from itertools import product
import json
from pathlib import Path
import sys


def require(test, reason):
    if not test:
        raise ValueError(reason)


def check(folder):
    grid = list(product([680, 740, 768, 799, 800, 801, 830, 860, 920],
                        [(0, 0), (60, -60), (60, 0), (60, 60)],
                        ("measured", "missing", "occluded"), ("forward", "return")))
    arms = ("current", "static", "whole", "arrival", "interval")
    with (folder / "cases.csv").open(newline="") as f:
        data = list(csv.DictReader(f))
    require(len(data) == 1080, "wrong length")
    seen, prefixes = set(), {}
    counts = defaultdict(Counter)
    for row in data:
        i, arm = int(row["request"]), row["arm"]
        require(0 <= i < 216 and arm in arms and (i, arm) not in seen, "row id")
        seen.add((i, arm))
        x, (bound, v), sensor, motion = grid[i]
        current = sensor == "measured"
        read_x = x + v//2 if current else x
        require((int(row["x0"]), int(row["bound"]), int(row["actual"]), row["sensor"],
                 row["x500"], row["motion"]) ==
                (x, bound, v, sensor, str(read_x) if current else "", motion), "wrong panel")
        peak = 3 if motion == "forward" else 2  # number of half-seconds since old measure
        gap = x + peak*v//2 - 800
        label = "PENETRATION" if gap < -1 else "CONTACT" if gap <= 1 else "FREE"
        require((str(gap), label) == (row["gap"], row["truth"]), "analytic truth")
        if arm == "current" and not current:
            expected = "UNKNOWN"
        else:
            age = (3 if arm == "whole" else peak) - int(current)
            radius = 0 if arm == "static" else bound*age//2
            expected = ("PASS" if read_x - radius >= 799 else "REJECT"
                        if read_x + radius < 799 else "UNKNOWN")
        require(expected == row["decision"], f"mismatch {i} {arm} {expected}")
        if arm != "interval":
            require((expected == "REJECT") == bool(row["witnesses"]), "missing witness")
        if arm != "static" and expected != "UNKNOWN":
            require((expected == "REJECT") == (label == "PENETRATION"), "wrong certificate")
        key = (x, bound, motion, sensor, row["x500"], arm)
        result = tuple(row[k] for k in ("decision", "reason", "windows_or_bounds", "witnesses"))
        require(prefixes.setdefault(key, result) == result, "different output from same observation")
        for group in ("all", f"bound={bound}", f"v={v}", sensor, motion, f"x={x}"):
            counts[f"{arm}/{group}"][f"{label}/{expected}"] += 1
    summary = json.loads((folder / "summary.json").read_bytes())
    require(summary == dict(counts=counts, violations=[]), "summary")
    print(f"Verified {len(data)} decisions on {len(grid)} requests. "
          f"Unique visible inputs per arm {len(prefixes)//len(arms)}.")


if __name__ == "__main__":
    check(Path(sys.argv[1]))

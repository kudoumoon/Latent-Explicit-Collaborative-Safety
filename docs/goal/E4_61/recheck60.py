"""Post-hoc arithmetic on the published E4.60 table. No runs or fitting."""
import csv
import hashlib
import math
from pathlib import Path


def brier(rows, name):
    return sum((1 / (1 + math.exp(-float(r[name + "_z"]))) - int(r["block"])) ** 2
               for r in rows) / len(rows)


def main():
    table = Path(__file__).resolve().parents[1] / "E4_60/data/cases.csv"
    if hashlib.sha256(table.read_bytes()).hexdigest() != (
            "7f46d60194f4c0e07ddf65a0ad2c6c3b7ef626b820637b25b592dc4972730079"):
        raise ValueError("table hash")
    with table.open(newline="") as stream:
        data = list(csv.DictReader(stream))
    total = len(data) * (brier(data, "J") - brier(data, "R"))
    print("metres block n J R net_share alerts_J alerts_R")
    for length, label in sorted({(r["end_m"], r["block"]) for r in data}):
        group = [r for r in data if (r["end_m"], r["block"]) == (length, label)]
        j, r = (brier(group, name) for name in ("J", "R"))
        print(length, label, len(group), round(j, 6), round(r, 6),
              f"{len(group) * (j-r) / total:.3%}",
              *(sum(float(row[name + "_z"]) >= 0 for row in group) for name in ("J", "R")))
    print("V_stored both VL_only VW_only neither")
    counts = {k: [0] * 4 for k in ("direct", "unresolved", "absent")}
    for row in data:
        if row["onset"] != "1":
            continue
        v = row["V_stored"]
        key = "absent" if v == "" else "direct" if float(v) < -.001 else "unresolved"
        l, w = (float(row[name + "_alt_gap"]) < -.001 for name in ("VL", "VW"))
        counts[key][2 * int(not l) + int(not w)] += 1
    for k, v in counts.items():
        print(k, *v)


if __name__ == "__main__":
    main()

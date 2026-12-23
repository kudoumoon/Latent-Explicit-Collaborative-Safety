"""Exploratory paired counts from already-scored tables. No model or threshold changes."""
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[2]))
from experiments.E4_61_exchange.summarize import gain, hits, read


def main():
    data = ROOT/"data"
    rows = read(data/"cases.csv")
    bench = [r for r in read(data/"choices.csv") if r["budget"] == "6000" and r["banned"] != "-1"]
    alt = [r for r in read(data/"cross.csv") if r["banned"] != "-1"]
    assert len(rows) == len(bench) == len(alt) == 2592
    assert all(int(b["case"]) == int(c["case"]) == i and b["banned"] == c["banned"] and
               b["uid"] == r["uid"] for i, (r, b, c) in enumerate(zip(rows, bench, alt)))
    first = np.array([r["onset"] == "1" for r in rows])
    layout = np.array([int(r["layout"]) for r in rows])
    no_direct = first & ~hits(bench, "stored")
    assert no_direct.sum() == 35
    d = {k: hits(alt, k+"_gap") for k in ("AV", "Shift", "Wrong", "Window",
                                         "AV_indexed", "Shift_indexed", "Wrong_indexed", "Window_indexed")}
    d.update({k: hits(bench, k+"_gap") for k in ("column", "W", "L", "X", "J", "rep", "radius")})
    result = {"residual35": {k: int(v[no_direct].sum()) for k, v in d.items()}}
    for k in ("AV", "AV_indexed"):
        result[k] = {m: gain(d[k][first], z[first], layout[first]) for m, z in d.items()}
    result["different"] = {k: np.flatnonzero(first & (d["AV_indexed"] != d[k])).tolist()
                           for k in ("column", "Window_indexed", "AV")}
    result["triple_overlap"] = dict(
        AV_gain_over_Window_also_in_columns=int(
            (first & d["AV_indexed"] & ~d["Window_indexed"] & d["column"]).sum()),
        AV_gain_over_columns_also_in_Window=int(
            (first & d["AV_indexed"] & ~d["column"] & d["Window_indexed"]).sum()))
    result["alert_changes"] = {m: sum((float(r[m]) >= .5) != (float(r["AV"]) >= .5)
                                      for r in rows) for m in ("SwapWeights", "FlatWeights")}
    result["av_vs_b33"] = {}
    for name in ("AV", "Context"):
        r = np.array([float(v[name]) >= .5 for v in rows])
        b = np.array([float(v["B"]) >= .5 for v in rows])
        truth = np.array([int(v["block"]) == 1 for v in rows])
        result["av_vs_b33"][name] = dict(
            restored=int((truth & r & ~b).sum()), lost=int((truth & ~r & b).sum()),
            cleared=int((~truth & ~r & b).sum()), new_false=int((~truth & r & ~b).sum()))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

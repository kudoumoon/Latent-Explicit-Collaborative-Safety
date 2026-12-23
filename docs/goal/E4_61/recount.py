"""Run with Python -B from the research checkout. No torch or private inputs."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
from experiments.E4_61_exchange.summarize import bench, read
from experiments.E4_61_exchange.metrics import summarize


def verify_equal(x, y):
    if isinstance(x, dict):
        assert x.keys() == y.keys()
        for key, value in x.items():
            verify_equal(value, y[key])
    elif isinstance(x, list):
        for a, b in zip(x, y, strict=True):
            verify_equal(a, b)
    elif type(x) is float:
        assert abs(x - y) < 1e-12
    else:
        assert x == y


def main():
    if not __debug__:
        raise ValueError("assertions must be enabled")
    data = HERE/"data"
    parent = HERE.parent/"E4_60/data/cases.csv"
    assert hashlib.sha256(parent.read_bytes()).hexdigest() == (
        "7f46d60194f4c0e07ddf65a0ad2c6c3b7ef626b820637b25b592dc4972730079")
    old = read(parent)
    assert len(old) == 2592
    choices = read(data/"choices.csv")
    for n, r in enumerate(choices):
        ref = old[n//8]
        assert int(r["case"]) == n//8 and all(r[k] == ref[k] for k in ("uid", "layout", "onset", "block"))
        assert int(r["budget"]) == [3000, 6000, 12000, 48000][n%4]
        banned = int(ref["direct"])//100 if n%8 >= 4 else -1
        assert banned == int(r["banned"])
        for field in r:
            if field.endswith("_gap"):
                k = int(r[field[:-4]])
                assert (k == -1 and not r[field]) or (
                    0 <= k < 300 and k//100 != banned and np.isfinite(float(r[field])))
    summary = bench(data/"choices.csv")
    verify_equal(summary, json.loads((data/"bench.json").read_text()))
    print("B1", len(choices), "rows verified")
    if sys.argv[1:] == ["--bench"]:
        return
    pred, cases = (read(data/f) for f in ("predictions.csv", "cases.csv"))
    for i, (r, score, ref) in enumerate(zip(pred, cases, old, strict=True)):
        assert all(score[k] == v for k, v in r.items())
        assert all(score[k] == ref[k] for k in ("uid", "path", "layout", "panel", "state",
                                              "fold", "end_m", "block", "onset", "direct", "B"))
        assert (int(r["layout"])-455101) % 6 == int(r["fold"])
        for k in score:
            if k.endswith("_gap"):
                assert 0 <= int(score[k[:-4]+"_tile"]) < 300 and np.isfinite(float(score[k]))
    for n, (r, x) in enumerate(zip(read(data/"address.csv"), read(data/"cross.csv"), strict=True)):
        assert all(x[k] == v for k, v in r.items())
        assert int(r["case"]) == n//2
        slot = int(old[n//2]["direct"])//100 if n%2 else -1
        assert int(r["banned"]) == slot
        for k in list(r)[2:]:
            idx, gap = int(r[k]), x[k+"_gap"]
            assert (idx == -1 and not gap) or (0 <= idx < 300 and idx//100 != slot and np.isfinite(float(gap)))
            if n%2 == 0 and not k.endswith("_indexed"):
                assert cases[n//2][k+"_tile"] == r[k] and cases[n//2][k+"_gap"] == gap
    verify_equal(summarize(data), json.loads((data/"summary.json").read_text()))
    print("A2", len(cases), "cases verified")


if __name__ == "__main__":
    main()

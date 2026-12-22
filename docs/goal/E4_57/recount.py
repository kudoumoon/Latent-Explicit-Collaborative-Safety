"""Read only public numeric evidence. Recompute the launch protocol from row-level tables."""
import csv
import hashlib
import itertools
import json
import math
from pathlib import Path
import sys

import numpy as np


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(folder, name, cols, pin):
    path = folder/(name+".csv")
    require(hashlib.sha256(path.read_bytes()).hexdigest() == pin, "hash "+name)
    with path.open(newline="") as f:
        reader = csv.DictReader(f)
        require(reader.fieldnames == cols.split(), "schema")
        found = list(reader)
    for row in found:
        require(None not in row, "column count")
        for key, val in row.items():
            if key not in ("panel", "state", "path", "route", "method"):
                require(len(val) < 40 and math.isfinite(float(val)), key)
    return found


def recount(folder):
    report = json.loads((folder/"result.json").read_text())
    endpoints = read(folder, "endpoints", "panel layout state path end_m block eligible logit "
                     "plus_logit minus_logit original plus minus rgb vae", report["files"]["endpoints"])
    density = read(folder, "density", "panel layout state segment route method target distractor "
                   "other_target other_distractor did", report["files"]["density"])
    require(len(density) == 1728 and len(endpoints) == 2592, "rows")
    require(0 <= report["closure"] < 1e-7, "adjoint")
    layouts = range(455101, 455125)
    groups = ("warp", "uniform")
    table = {}
    for r in density:
        key = r["panel"], int(r["layout"]), r["state"], r["method"]
        require(r["route"] == r["state"][int(r["segment"])-1], "reference route")
        require(int(r["segment"]) == 1+int(r["state"].startswith("X")), "segment")
        x = [float(r[k]) for k in ("target", "distractor", "other_target", "other_distractor")]
        did = (x[0]-x[1])-(x[2]-x[3])
        require(abs(did-float(r["did"])) < 1e-10 and min(x) >= 0, "contrast")
        table[key] = did
    ci = {}
    for group in groups:
        for seg, states in enumerate((("UV", "VU"), ("XU", "XV")), 1):
            stats = {}
            for method in "original xx attention value window plus minus vplus vminus".split():
                stats[method] = np.array([sum(table[group, i, s, method] for s in states)/2
                                          for i in layouts])
            for name, a, b in [("vs_xx", "xx", "xx"), ("vs_pair", "plus", "minus"),
                               ("vs_content", "vplus", "vminus"), ("vs_window", "window", "window"),
                               ("vs_attention", "attention", "attention")]:
                stats[name] = stats["original"]-(stats[a]+stats[b])/2
            key = f"{group}_{seg}"
            idx = np.random.default_rng(457).integers(24, size=(10000, 24))
            ci[key] = {}
            for method, x in stats.items():
                lo, hi = np.quantile(x[idx].mean(1), [.025, .975])
                vals = [float(x.mean()), float(lo), float(hi)]
                ref = report["intervals"][key][method]
                np.testing.assert_allclose(vals, [ref[k] for k in ("mean", "lo", "hi")],
                                           rtol=0, atol=1e-10)
                ci[key][method] = vals
    gate = all(ci["warp_1"][m][1] > 0 for m in ("original", "vs_xx", "vs_pair", "vs_content"))
    require(gate == report["gate"], "gate")
    scores = {}
    for r in endpoints:
        scores[r["panel"], int(r["layout"]), r["state"], r["path"], float(r["end_m"])] = r
    old = Path(__file__).resolve().parents[1]/"E4_55"/"data"/"scores.csv"
    with old.open(newline="") as f:
        prior = {(r["panel"], int(r["layout"]), r["state"], r["path"], float(r["end_m"])): r
                 for r in csv.DictReader(f) if r["panel"] in groups}
    require(len(prior) == len(scores) == 2592 and scores.keys() == prior.keys(), "score keys")
    counts = {}
    for group in groups:
        rows = []
        for i, a, b, path in itertools.product(layouts, "UVX", "UVX", "UV"):
            survival = np.ones(3)
            prior_survival = dict(offset_c=1., rgb=1., vae=1.)
            event = 1 if a == path else 2 if b == path else 3
            for j, end in enumerate((.4, .6, .8)):
                key = (group, i, a+b, path, end)
                r = scores[key]
                require(int(r["block"]) == int(prior[key]["block"]) == int(event <= j)
                        and int(r["eligible"]) == int(j <= event), "label")
                y = np.array([float(r[k]) for k in ("logit", "plus_logit", "minus_logit")])
                survival *= np.exp(-np.logaddexp(0., y))
                probs = [float(r[k]) for k in ("original", "plus", "minus")]
                np.testing.assert_allclose(probs, 1.-survival, atol=1e-10, rtol=0)
                for col, orig in [("original", "offset_c"), ("rgb", "rgb"), ("vae", "vae")]:
                    h = float(prior[key][orig])
                    if orig == "offset_c":
                        require(abs(h-1./(1.+math.exp(-y[0]))) < 2e-6, "conditional hazard")
                    prior_survival[orig] *= 1.-h
                    require(abs(float(r[col])-(1.-prior_survival[orig])) < 2e-6, "old prefix")
                rows.append(r)
        for method in ("original", "plus", "minus", "rgb", "vae"):
            errors = [0]*6
            for r in rows:
                hit = float(r[method]) >= .5
                y = bool(int(r["block"]))
                was = (float(r["original"]) >= .5) == y
                for k, x in enumerate([1, y, y and not hit, hit and not y,
                                       hit == y and not was, hit != y and was]):
                    errors[k] += int(x)
            counts[group+"_"+method] = errors
            require(errors == [report["counts"][group+"_"+method][k] for k in
                    ("n", "hazards", "miss", "false_alarm", "fixed", "harmed")], "alarm accounting")
    return dict(gate=gate, intervals=ci, counts=counts)


if __name__ == "__main__":
    path = Path(sys.argv[1]) if len(sys.argv) == 2 else Path(__file__).parent/"data"
    print(json.dumps(recount(path), sort_keys=True, allow_nan=False, indent=2))

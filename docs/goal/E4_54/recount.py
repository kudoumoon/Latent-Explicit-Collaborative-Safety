"""Recompute the registered decision from public files. Python 3.10+ and NumPy."""
import csv
import hashlib
import json
from math import isclose
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parent/"data"
MAIN = "b33_align"
BASE = "b33"
CHALLENGERS = ("b33_mean", "b33_reverse", "frozen_mean", "frozen_reverse")
TAGS = ("b33", "b33_align", "b33_mean", "b33_reverse", "frozen_mean", "frozen_reverse",
        "phase_only", "vae", "vae_align", "vae_mean", "vae_reverse", "action", "current",
        "rgb", "rgb_exact", "b33_rgb", "prediction")
KEYS = list(range(454101, 454125))


def read(name):
    with (DATA/(name+".csv")).open(newline="") as f:
        return list(csv.DictReader(f))


def same(x, y):
    if not isclose(float(x), float(y), rel_tol=1e-10, abs_tol=2e-13):
        raise ValueError((x, y))


def aggregate():
    checks = {}
    for line in (DATA/"SHA256SUMS").read_text().splitlines():
        wanted, f = line.split("  ")
        assert Path(f).name == f and f not in checks
        checks[f] = hashlib.sha256((DATA/f).read_bytes()).hexdigest()
        assert checks[f] == wanted
    assert set(checks) == {p.name for p in DATA.glob("*.csv")}
    paths = {}
    for r in read("scores"):
        state, q = r["state"], r["path"]
        key = int(r["layout"]), state, q
        first = state.find(q)+1 if q in state else 3
        assert first == int(r["target"])
        idx = (.4, .6, .8).index(float(r["end_m"]))
        assert int(r["block"]) == int(idx >= first)
        rows = paths.setdefault(key, {})
        assert idx not in rows
        rows[idx] = r
    assert len(paths) == 432 and all(set(v) == {0, 1, 2} for v in paths.values())
    return paths


def reconstruct(paths, name):
    curves, raw = {}, {}
    for k, values in paths.items():
        y = np.array([float(values[i][name]) for i in range(3)])
        assert ((0 <= y) & (y <= 1)).all()
        if name == "prediction":
            risk, flag = 1-y, y < .8
            raw[k] = np.diff(np.r_[0., risk])
        else:
            risk = np.array([1-np.prod(1-y[:i+1]) for i in range(3)])
            flag = risk >= .5
            raw[k] = y
        curves[k] = (risk, flag)
    rates = []
    for j in range(3):
        counts = [0, 0]
        brier = 0.
        for k, (risk, flag) in curves.items():
            truth = int(paths[k][j]["block"])
            counts[0] += int(truth and not flag[j])
            counts[1] += int(not truth and flag[j])
            brier += (risk[j]-truth)**2/432
        rates.append((*counts, brier))
    return curves, rates, raw


def primary(curve, method, saved):
    stats = []
    for layout in KEYS:
        rows = []
        for q, r in [("U", "V"), ("V", "U")]:
            positive = [curve[layout, q+d, q] for d in ("X", r)]
            negative = [curve[layout, a+b, q] for a in ("X", r) for b in ("X", r)]
            u, v = [c[0][1] for c in positive]
            a, b = [c[1][1] for c in positive]
            maximum = max(c[0][1] for c in negative)
            margin = min(u, v) - maximum
            both, clean = int(a and b), int(a and b and not any(c[1][1] for c in negative))
            measures = dict(hmin=min(u, v), lmax=maximum, margin=margin, double=both,
                            lost=int(a and not b), gained=int(b and not a), neither=int(not a and not b),
                            positive=int(margin > 0), clean=clean, absolute=abs(v-u), change=v-u)
            for key, x in measures.items():
                same(x, saved[method, layout, q][key])
            rows.append(list(measures.values()))
        stats.append(np.mean(rows, axis=0))
    return dict(zip(measures, np.array(stats).T))


def decisions():
    paths = aggregate()
    saved = {(r["method"], int(r["layout"]), r["path"]): r for r in read("pairs")}
    stats = {(r["method"], float(r["end_m"])): r for r in read("rates")}
    ci = {(r["comparison"], r["metric"]): r for r in read("intervals")}
    assert len(saved) == 17*48 and len(stats) == 17*3
    assert sum(int(r["equal_near"]) for r in saved.values()) == 17*48
    draw = np.random.Generator(np.random.PCG64(454)).integers(24, size=(10000, 24))
    weights = np.array([np.bincount(v, minlength=24)/24 for v in draw])

    def interval(key, metric, vector):
        r = ci[key, metric]
        means = weights @ vector
        estimate = vector.mean()
        lo, hi = np.percentile(means, (2.5, 97.5))
        for x, k in zip((estimate, lo, hi), ("estimate", "lo", "hi")):
            same(x, r[k])
        return float(lo)

    results, counts = {}, {}
    for method in TAGS:
        curves, rates, raw = reconstruct(paths, method)
        for length, values in zip((.4, .6, .8), rates):
            r = stats[method, length]
            for k, x in zip(("false_safe", "false_block", "brier"), values):
                same(x, r[k])
        counts[method] = np.array(rates)[:, :2]
        results[method] = primary(curves, method, saved)
        for k, vector in results[method].items():
            interval(method, k, vector)
        cells = [r for r in read("effects") if r["method"] == method]
        assert len(cells) == 240
        for cell in cells:
            q, fixed = cell["path"], cell["fixed"]
            j = 1 if cell["segment"] == "near" else 2
            alternatives = [q, ("V" if q == "U" else "U"), "X"]
            states = [s+fixed if j == 1 else fixed+s for s in alternatives]
            vals = [raw[int(cell["layout"]), s, q][j] for s in states]
            same(int(vals[0] > max(vals[1:])), cell["hit"])
            same(vals[0]-max(vals[1:]), cell["margin"])
    lower = {}
    for name in TAGS:
        if name == MAIN:
            continue
        lower[name] = {k: interval(MAIN+"-minus-"+name, k, results[MAIN][k]-v)
                       for k, v in results[name].items()}
    decoder = read("decoder")
    assert len(decoder) == 1296
    mse = {}
    for k in ("b33", "vae"):
        for kind in ("residual", "project"):
            prefix = k+"_"+kind+"_"
            rows = {name: [float(row[prefix+name]) for row in decoder]
                    for name in ("align", "reverse", "mean")}
            for name in list(rows):
                if name != "align":
                    rows["align-minus-"+name] = np.subtract(rows["align"], rows[name])
            for name, v in rows.items():
                vec = np.array(v).reshape(24, 54).mean(1)
                interval(prefix+name, "mse", vec)
                mse[prefix+name] = float(vec.mean())
    ue = read("ue_by_map")
    assert len(ue) == 17*4*2*2*2

    def errors(name, arm, length):
        items = [r for r in ue if r["label"] == "body" and r["family"] == arm
                 and float(r["end_m"]) == length and r["method"] == name]
        assert len(items) == 4 and {int(r["map"]) for r in items} == {1, 2, 3, 4}
        return tuple(sum(int(row[k]) for row in items) for k in ("false_safe", "false_block"))

    local = min(lower[BASE]["margin"], lower[BASE]["double"]) > 0
    matched = all(lower[k]["margin"] > 0 for k in CHALLENGERS)
    residual = all(mse["b33_residual_align-minus-"+k] < 0 for k in ("mean", "reverse"))
    main_stable = bool((counts[MAIN][1:] <= counts[BASE][1:]).all())
    ue_long = errors(MAIN, "A", .92) == (0, 0)
    ue_other = all(errors(MAIN, k, d)[1] <= errors(BASE, k, d)[1] for k, d in
                   [("A", .46), ("D2", .46), ("D2", .92)])
    return dict(local_repair=local, four_margin_controls=matched, residual_better=residual,
                phase_evidence=local and matched and residual, both_lengths=main_stable,
                ue_body_long=ue_long, ue_other_no_more_alarms=ue_other,
                eligible_for_consideration=local and matched and residual and main_stable
                and ue_long and ue_other)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions must be enabled")
    print(json.dumps(decisions(), indent=2))

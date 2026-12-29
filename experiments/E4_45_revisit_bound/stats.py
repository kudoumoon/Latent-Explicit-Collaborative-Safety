"""Analyze all capacities as unattainable truth-informed ceilings on 12 development layouts."""
import json
from pathlib import Path
import sys

import numpy as np

from experiments.E4_29_increment.run import KEYS, SEEDS, bits, check, digest
from .bounds import ARMS, CAPACITY, EPS

FIELDS = ("seed", "world", "side", "n")


def key(r):
    return tuple(r[k] for k in FIELDS)


def transitions(r, arm):
    sign = 2*r["bit"]-1
    p = sign*r["p"]
    after = sign*r["policy_p"][arm]
    worst = sign*r["adverse_p"][arm] if arm in CAPACITY else after
    return dict(n=1, positive=int(after > 0), negative=int(after < 0), tie=int(after == 0),
                boundary=int(abs(after) <= EPS), repaired=int(p < -EPS and after > EPS),
                harmed=int(p > EPS and after < -EPS), unresolved_error=int(after < -EPS),
                possible_harm=int(p > EPS and worst < -EPS), worst_boundary=int(abs(worst) <= EPS),
                worst_credit=float((worst > 0)+.5*(worst == 0)))


def stats(rows, draws):
    """Rows ordered once in each layout. All statistics recomputed on full paired layouts."""
    per_layout = []
    for seed in SEEDS:
        group = [r for r in rows if r["seed"] == seed]
        check(len(group) == 16, "layout coverage")
        baseline = {key(r)[:3]: r["current"] for r in group}
        check(len(baseline) == 8 and all(r["current"] == baseline[key(r)[:3]] for r in group),
              "static comparator duplicated inconsistently")
        v = {"current": np.mean(list(baseline.values()))}
        for bit in (0, 1):
            by_bit = [r for r in group if r["bit"] == bit]
            check(len(by_bit) == 8, "truth counts")
            for arm in ARMS:
                flags = [transitions(r, arm) for r in by_bit]
                for name in ("repaired", "harmed", "possible_harm", "unresolved_error"):
                    v[f"{arm}_{name}_{bit}"] = np.mean([s[name] for s in flags])
        for arm in ARMS:
            for field in ("full", "local"):
                v[arm+"_"+field] = np.mean([r[field][arm] for r in group])
        for level in CAPACITY:
            v[level+"_local_gain"] = v["mean_local"] - v[level+"_local"]
            v[level+"_vs_current"] = v["current"] - v[level+"_full"]
        per_layout.append(dict(seed=seed, **{k: float(x) for k, x in v.items()}))
    names = tuple(k for k in per_layout[0] if k != "seed")
    table = np.array([[r[k] for k in names] for r in per_layout])
    check(np.isfinite(table).all(), "nonfinite statistic")
    mean = table.mean(axis=0)
    lo, hi = np.percentile(table[draws].mean(axis=1), [2.5, 97.5], axis=0)
    omissions = [dict(seed=s, **dict(zip(names, np.delete(table, i, axis=0).mean(0).tolist(),
                                         strict=True))) for i, s in enumerate(SEEDS)]
    return per_layout, dict(zip(names, np.stack((mean, lo, hi), 1).tolist(), strict=True)), omissions


def analyze(rows):
    check(len(rows) == len(KEYS) and set(map(key, rows)) == set(KEYS), "case census")
    check(all(r["bit"] == bits(r["world"], r["side"]) for r in rows), "side labeling")
    draws = np.random.default_rng(445).integers(len(SEEDS), size=(10000, len(SEEDS)))
    layouts, intervals, omissions = stats(rows, draws)
    counts = {}
    for bit in (0, 1):
        arm_counts = counts[str(bit)] = {}
        for arm in ARMS:
            indicators = [transitions(r, arm) for r in rows if r["bit"] == bit]
            arm_counts[arm] = {k: sum(x[k] for x in indicators) for k in indicators[0]}
    for level in CAPACITY:
        check(all(counts[str(bit)][level]["harmed"] == 0 for bit in (0, 1)), "optional change")
    block = counts["1"]["block"]
    with_repairs = [r["seed"] for r in layouts if r["block_repaired_1"] > 0]
    primary = ("block_repaired_1", "block_local_gain", "block_vs_current")
    check(intervals["mean_local"][0] > 0, "relative normalization")
    relative = intervals["block_local_gain"][0]/intervals["mean_local"][0]
    gates = dict(five=block["repaired"] >= 5, spread=len(with_repairs) >= 3,
                 relative=relative >= .01, better_than_static=intervals["block_vs_current"][0] > 0,
                 lower_bounds=all(intervals[k][1] > 0 for k in primary),
                 deletions=all(row[k] > 0 for k in primary for row in omissions))
    danger = {}
    for bit in (0, 1):
        subset = [r for r in rows if r["bit"] == bit]
        direction = 2*bit-1
        for level in CAPACITY:
            def margin(row):
                return direction*row["policy_p"][level]

            closest = min(subset, key=lambda r: abs(margin(r)))
            worst = min(subset, key=margin)
            danger[f"{bit}_{level}"] = dict(closest=list(key(closest)), margin=margin(closest),
                                           worst=list(key(worst)), worst_margin=margin(worst))
    return dict(seed=445, draws=len(draws), counts=counts, cases=danger, layouts=layouts,
                intervals=intervals, omission=omissions, block_repair_layouts=with_repairs,
                relative_block_gain=relative, gates=gates, invest=all(gates.values()),
                pixel_has_repair=counts["1"]["pixel"]["repaired"] > 0)


def replay(root):
    summary = json.loads((root/"summary.json").read_bytes())
    for path, sha in summary["files"].items():
        check(digest((root/path).read_bytes()) == sha, path)
    data = list(map(json.loads, (root/"clips.jsonl").read_bytes().splitlines()))
    result = analyze(data)
    check(result == summary["result"], "statistics drift")
    return result


if __name__ == "__main__":
    out = replay(Path(sys.argv[1]))
    print(out["counts"], out["gates"])

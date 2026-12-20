"""Rebuild E4.43 from the public projections and verify every gate and paired statistic."""
import json
from pathlib import Path

import numpy as np

from experiments.E4_29_increment.run import SEEDS, check, digest
from experiments.E4_43_spatial_template.metrics import EPS, TERMS, check_closure
from experiments.E4_43_spatial_template.run import classify, contrasts
from experiments.E4_43_spatial_template.stats import CROSSED, evaluate, group_key


def discrepancy(new, archived):
    """Only numerical reductions may differ within D01 closure tolerance."""
    if isinstance(new, dict):
        check(set(new) == set(archived), "field mismatch")
        return max((discrepancy(v, archived[k]) for k, v in new.items()), default=0.)
    if isinstance(new, list):
        return max((discrepancy(a, b) for a, b in zip(new, archived, strict=True)), default=0.)
    if isinstance(new, float):
        check(isinstance(archived, float) and abs(new - archived) <= EPS, "reduction drift")
        return abs(new - archived)
    check(type(new) is type(archived) and new == archived, "discrete mismatch")
    return 0.


def main():
    root = Path(__file__).resolve().parents[1] / "docs/goal/E4_43/data"
    record = json.loads((root / "record.json").read_bytes())
    check(record["exit"] == 0, "capture exit")
    for name, sha in record["files"].items():
        check(digest((root / name).read_bytes()) == sha, name)

    def load(name):
        return list(map(json.loads, (root / (name + ".jsonl")).read_bytes().splitlines()))

    summary = json.loads((root / "summary.json").read_bytes())
    cells, groups, controls = load("cells"), load("groups"), load("controls")
    check((len(cells), len(groups), len(controls)) == (576, 96, 96), "census")
    look = {}
    for r in cells:
        check_closure(r["terms"])
        key = (r["stage"], group_key(r), r["a"], r["b"])
        check(key not in look, "duplicate")
        look[key] = r
    original = load("cross")
    mat = {(a["target"], a["effect"], a["side"], a["opposite"], a["n"]): a for a in original}
    check(len(mat) == len(original) == 384, "cross-layout census")
    for r in groups + controls:
        stage = r["stage"]
        seed, side, opposite, noise = group_key(r)

        def proj(a, b):
            row = look[stage, group_key(r), a, b]
            check(row["N"] == r["N"], "support")
            return np.array([row["terms"][k] for k in TERMS])

        if stage == "model":
            grid = np.array([[proj(a, b) for b in (0, 1)] for a in (0, 1)])
            expected = contrasts(grid)
        else:
            expected = {stage: proj(1, 1)-proj(0, 0)}
        r["projection"] = {}
        for effect, values in r["terms"].items():
            if effect in CROSSED:
                check(abs(values.pop("K") - r["numerator"][effect].pop("K") / r["N"]) < EPS,
                      "K normalization")
                r["projection"][effect] = [
                    mat[t, effect, side, opposite, noise]["numerator"][SEEDS.index(seed)]
                    for t in SEEDS]
            check_closure(values)
            check(all(values[k] == v for k, v in zip(TERMS, expected[effect], strict=True)),
                  "factorial mismatch")
    accuracy = classify(cells)
    rt = float(np.mean([x["accuracy"] for x in accuracy if x["source"] == "roundtrip"]))
    decision, stats, cross = evaluate(groups, controls, rt)
    check(accuracy == summary["accuracy"], "accuracy drift")
    for computed, stored in ((decision, {k: summary[k] for k in decision}),
                             (stats, load("stats")), (cross, original)):
        print("largest absolute difference",
              discrepancy(json.loads(json.dumps(computed, allow_nan=False)), stored))
    for term, values in decision["gates"].items():
        print(term, values["passed"], values["d_rank"], values["d_minus_001_rt"])


if __name__ == "__main__":
    main()

"""Deterministic, offline summaries of all locked out-of-fold predictions."""
import csv
import json
from pathlib import Path
import sys

import numpy as np

RESAMPLE = np.random.default_rng(461).integers(24, size=(10000, 24))


def interval(delta, layout):
    means = np.array([delta[layout == i].mean() for i in range(455101, 455125)])
    assert np.isfinite(means).all()
    lo, hi = np.quantile(means[RESAMPLE].mean(1), [.025, .975])
    return [float(v) for v in (means.mean(), lo, hi)]


def gain(candidate, reference, layout):
    return dict(fixed=int((candidate & ~reference).sum()), lost=int((reference & ~candidate).sum()),
                advantage=interval(candidate.astype(float)-reference, layout))


def read(file):
    with Path(file).open(newline="") as f:
        return list(csv.DictReader(f))


def hits(group, key):
    return np.array([r[key] != "" and float(r[key]) < -.001 for r in group])


def bench(file):
    data = read(file)
    assert len(data) == 20736
    out = {}
    for banned in (False, True):
        for budget in (3000, 6000, 12000, 48000):
            group = [r for r in data if (int(r["banned"]) != -1) == banned and int(r["budget"]) == budget]
            assert [int(r["case"]) for r in group] == list(range(2592))
            first, positive = [np.array([r[k] == "1" for r in group]) for k in ("onset", "block")]
            assert first.sum() == 480 and positive.sum() == 768
            layout = np.array([int(r["layout"]) for r in group])[first]
            ids = [k[:-4] for k in group[0] if k.endswith("_gap")]
            hit = {k: hits(group, k+"_gap") for k in ids}
            for k in ("stored", "column_stored"):
                hit[k] = hits(group, k)
            summary = {k: [int(x[first].sum()), int(x[positive].sum()), int(x[~positive].sum())]
                       for k, x in hit.items()}
            excluded = np.array([int(r["excluded"]) for r in group])
            changed = np.array([r["L"] != r["plainL"] for r in group])
            out[str(budget)+("_ban" if banned else "_open")] = dict(
                counts=summary, reads={k: sum(int(r[k]) >= 0 for r in group) for k in ids},
                L_vs={k: gain(hit["L"][first], x[first], layout) for k, x in hit.items()},
                excluded=[int(excluded.sum()), int((excluded > 0).sum()), int(excluded[first].sum())],
                changed=[int(changed.sum()), int(changed[first].sum())])
    return out


if __name__ == "__main__":
    print(json.dumps(bench(sys.argv[1]), indent=2, allow_nan=False))

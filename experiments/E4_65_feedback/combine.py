"""Seal one independent point per policy before measuring errors."""
import csv
import gzip
import json
from pathlib import Path
import sys

import numpy as np

from experiments.E4_64_joint.panel import ROOT, read, require, save, sha
from .memory import TEMP, Body, EPS


def load(root, pin):
    require(sha(root/"done.json") == pin, "receipt")
    for f, v in json.loads((root/"done.json").read_bytes()).items():
        require(sha(root/f) == v, f)


def risk(a):
    tables = []
    for key in ("original", "reverse"):
        old = read(ROOT/"E4_64/data"/(key+".csv"))
        new = read(a/(key+".csv"))
        values = []
        for i, (v, w) in enumerate(zip(old, new, strict=True)):
            require(v["case"] == w["case"] == str(i), "case")
            values.append([1., float(v["old_AV"]), float(v["joint"]),
                           *[np.exp(-np.logaddexp(0., -float(w[k]))) for k in ("positive", "feedback")]])
        tables.append(np.array(values).reshape(-1, 6, 5))
    return np.stack(tables)


def options(bank, count):
    conflict = np.arange(len(bank)) < count
    uniform = np.zeros_like(conflict)
    edge = uniform.copy()
    uniform[TEMP:TEMP+13] = bank["valid"][TEMP:TEMP+13]
    edge[TEMP+13:] = bank["valid"][TEMP+13:]
    consistent = conflict & (bank["valid"] == 1) & (bank["difference"] == 0)
    return dict(conflict=conflict, edge=edge, fixed=uniform | conflict,
                merged=edge | conflict, consistent=edge | consistent)


def masks(support):
    return support.astype(np.int16) @ (1 << np.arange(6))


def select(bank, count, dist, passed, weights):
    hard = (dist < Body.radius-EPS) & passed[None]
    soft = np.exp(-dist/Body.radius)
    for name, allowed in options(bank, count).items():
        possible = np.unique(masks(hard[allowed]))
        inc = any((a & b) not in (a, b) for a in possible for b in possible)
        for when, overlap in (("prior", soft), ("late", hard)):
            ids = np.flatnonzero(allowed & overlap.any(1))
            if len(ids):
                picks = ids[(overlap[ids] @ weights).argmax(0)]
            else:
                picks = np.full(weights.shape[1], -1)
            for m, idx in enumerate(picks):
                role = "none" if idx < 0 else "conflict" if idx < TEMP else "fixed" if idx < TEMP+13 else "edge"
                meta = [-1]*4 if idx < 0 else [int(bank[idx][k]) for k in
                                               ("address", "lost", "valid", "difference")]
                cover = 0 if idx < 0 else int(masks(hard[idx]))
                yield [name, when, m, len(ids), int(inc), max((int(v).bit_count() for v in possible), default=0),
                       idx, role, *meta, cover]


def run(out, a, b, pin_a, pin_b):
    load(a, pin_a)
    load(b, pin_b)
    scores = risk(a)
    with np.load(b/"bank.npz") as f:
        rows = {k: f[k] for k in f.files}
    roles = ["geometry", "old_AV", "joint", "positive", "feedback"]
    seen = set()
    with gzip.open(out/"writes.csv.gz", "xt", newline="") as dst:
        w = csv.writer(dst, lineterminator="\n")
        w.writerow(["flip", "history", "removed", "same", "same_depth", "pass_mask", "pool",
                    "when", "method", "choices", "incomparable", "max_cover", "index", "source",
                    "address", "tick", "valid", "difference", "support"])
        for i, h in enumerate(rows["history"]):
            flip, removal = rows["flip"][i], rows["removed"][i]
            key = (flip, h, removal)
            require(key not in seen, "duplicate")
            seen.add(key)
            same = rows["same"][i]
            passed = rows["decision"][i] == "PASS"
            weight = scores[flip, h] if same else np.ones((6, 1))
            ident = [*key, int(same), int(rows["same_depth"][i]), int(masks(passed))]
            for row in select(rows["bank"][i], rows["size"][i], rows["distance"][i], passed, weight):
                row[2] = roles[row[2]]
                w.writerow(ident+row)
    require(len(seen) == 5880, "coverage")
    save(out/"done.json", {"a": pin_a, "b": pin_b, "writes.csv.gz": sha(out/"writes.csv.gz")})


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:4]), *sys.argv[4:])

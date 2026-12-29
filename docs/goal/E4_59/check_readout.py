"""Replay archived scores on CPU in NumPy from all saved parameters."""
import csv
import json
from pathlib import Path
import sys

import numpy as np
import torch
from scipy.special import expit

from experiments.E4_59_recheck.train import HEADS, TESTS, load, select_inputs
from experiments.E4_52_history_binding.protocol import sha, check

base, out = map(Path, sys.argv[1:])
receipt = json.loads((out/"done.json").read_text())
check(receipt["pin"] == sha(base/"prepared.json"), "parent")
for name, value in receipt["files"].items():
    check(sha(out/name) == value, name)
_, rows, x = load(base)
weights = torch.load(out/"weights.pt", map_location="cpu", weights_only=True)
with (out/"cases.csv").open() as f:
    table = list(csv.DictReader(f))
check(len(table) == len(rows) == 2592 and len(weights) == 42, "census")
folds = np.array([r["fold"] for r in rows])
errors = []
for name in HEADS+TESTS:
    m = "GP" if name in TESTS else name
    features = select_inputs(x, name)
    for j in range(6):
        ix = np.flatnonzero(folds == j)
        params = weights[m+str(j)]
        check(np.array_equal(params["train"].numpy(), np.flatnonzero(folds != j)), "train/test")
        p = {k: v.numpy() for k, v in params["model"].items()}
        h = (features[ix]-params["mu"].numpy())/params["scale"].numpy()
        u = h @ p["0.weight"].T + p["0.bias"]
        z = (u*expit(u) @ p["2.weight"].T + p["2.bias"])[..., 0]
        expected = np.array([float(table[i][name+"_z"]) for i in ix])
        selected = np.array([int(table[i][name+"_tile"]) for i in ix])
        errors.append(float(abs(expected-z.max(1)).max()))
        check(np.max(abs(z[np.arange(len(ix)), selected]-z.max(1))) < 1e-9, "nonmaximal")
check(max(errors) < 1e-9, "score reconstruction")
print(len(errors), "blocks", "maximum logit discrepancy", max(errors))

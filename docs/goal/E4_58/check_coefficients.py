"""Offline audit from saved kernels and coefficients, no fitting. Pass both run directories."""
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

gram, fit = map(Path, sys.argv[1:])
if not __debug__:
    raise RuntimeError("Verification requires assertions")
receipt = json.loads((fit / "done.json").read_text())
assert hashlib.sha256((gram / "gram.json").read_bytes()).hexdigest() == receipt["pin"]
assert hashlib.sha256((gram / "raw.npz").read_bytes()).hexdigest() == json.loads(
    (gram / "gram.json").read_text())["sha"]
for name, expected in receipt["files"].items():
    assert hashlib.sha256((fit / name).read_bytes()).hexdigest() == expected
with (fit / "predictions.csv").open() as f:
    rows = list(csv.DictReader(f))
with np.load(gram / "raw.npz", allow_pickle=False) as archive:
    x = dict(archive)
swap = np.arange(2592).reshape(432, 2, 3)[:, ::-1].ravel()
x["wrong"] = x["P"][swap][:, swap]
x["avg"] = (x["P"] + x["P"][swap] + x["P"][:, swap] + x["wrong"])/4


def parts(g, train, test):
    mu = g[:, train].mean(1)
    base = mu[train].mean()
    diag = g.diagonal() - 2*mu + base
    norm = diag[train].mean()
    cross = g[np.ix_(test, train)] - mu[test, None] - mu[train] + base
    return cross/norm, diag[test, None]/norm, diag[train]/norm


errors = []
with np.load(fit / "coefficients.npz", allow_pickle=False) as saved:
    for fold in range(6):
        tr = np.array([i for i, r in enumerate(rows) if int(r["fold"]) != fold and int(r["at_risk"])])
        te = np.array([i for i, r in enumerate(rows) if int(r["fold"]) == fold])
        assert np.array_equal(tr, saved[f"train_{fold}"])
        block = {m: parts(g, tr, te) for m, g in x.items()}
        block["Pswap"] = parts(x["P"], tr, swap[te])
        block["Pmean"] = 0., 0., block["P"][2]
        for m in "P Q W avg wrong B BP BQ Bwrong BPswap BPmean Pswap".split():
            model = m.removesuffix("swap").removesuffix("mean")
            if m.startswith("B") and m != "B":
                dot, sq1, sq2 = [(a+b)/2 for a, b in zip(block["B"], block[m[1:]])]
            else:
                dot, sq1, sq2 = block[m]
            k = 1 + .5*dot + .5*np.exp(dot-.5*sq1-.5*sq2)
            z = k @ saved[f"{model}_{fold}"]
            recorded = np.array([float(rows[i][m+"_logit"]) for i in te])
            errors.append(float(np.max(np.abs(z-recorded))))
assert len(errors) == 72 and np.isfinite(errors).all() and max(errors) < 1e-8
print(len(errors), "logit blocks, max absolute discrepancy", max(errors))

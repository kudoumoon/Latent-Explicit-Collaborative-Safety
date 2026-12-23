"""Independent CPU parameter replay and physical scoring for E4.61 A2."""
import csv
import json
from pathlib import Path
import sys

import numpy as np
from scipy.special import expit, softmax
import torch

from experiments.E4_52_history_binding.protocol import check, sha, store
from experiments.E4_59_recheck.physical import EPS, verify
from experiments.E4_59_recheck.train import write
from .bench import patches, retain
from .memory import select_tile
from .train import ARMS, inputs, EXTRA

COMPARE = ("AV", "Shift", "Wrong", "Window")
PARENT = Path("docs/goal/E4_60/data/cases.csv")
REFERENCE = "7f46d60194f4c0e07ddf65a0ad2c6c3b7ef626b820637b25b592dc4972730079"


def forward(params, data, test, name):
    h, w, z = data
    key = name if name in ARMS else "AV"
    src = test ^ 1 if key == "Wrong" else test
    x = np.concatenate([w[test], z[int(key == "Shift"), src]], axis=3)
    mu, rms, m, s = [v.numpy() for v in params["norm"]]
    x = (x-m)/s
    context = (h[test]-mu)/rms
    if key in ("Trajectory", "Context", "Window"):
        x[..., 1:] = 0.
    if key == "Trajectory":
        context.fill(0.)
    if key == "Context":
        x.fill(0.)
    weights = {n: a.numpy() for n, a in params["model"].items()}

    def affine(t, field):
        return t @ weights[field+".weight"].T + weights[field+".bias"]

    c = affine(context, "context")
    latent = np.tanh(affine(x, "local")+c[:, :, None])
    score = affine(latent, "where")[..., 0]
    attention = softmax(score, axis=-1)
    if name == "SwapWeights":
        attention = attention[np.arange(len(test)) ^ 1]
    if name in ("Uniform", "FlatWeights"):
        attention.fill(1/300.)
    pool = (attention[..., None]*latent).sum(2)
    if name in ("Detached", "Context"):
        pool.fill(0.)
    z = affine(np.concatenate((c, pool), axis=2), "risk")[..., 0]
    return 1-np.cumprod(expit(-z), axis=1), np.maximum.accumulate(score, axis=1)


def replay(run, data, folds):
    params = torch.load(run/"weights.pt", map_location="cpu", weights_only=True)
    with np.load(run/"risk.npz", allow_pickle=False) as f:
        risks = dict(f)
    with np.load(run/"location.npz", allow_pickle=False) as f:
        scores = dict(f)
    errors = {}
    for f in range(6):
        train, test = np.flatnonzero(folds != f), np.flatnonzero(folds == f)
        for name in ARMS+EXTRA:
            key = (name if name in ARMS else "AV")+str(f)
            state = params[key]
            check(np.array_equal(train, state["train"].numpy()), "training membership")
            risk, loc = forward(state, data, test, name)
            for label, output, copy in (("risk", risks, risk), ("address", scores, loc)):
                if name in output:
                    diff = float(np.abs(copy-output[name][test]).max())
                    check(diff < 1e-8, "CPU replay "+label+key)
                    errors[label+name+str(f)] = diff
    check(len(errors) == 120, "model replay coverage")
    return risks, scores, errors


def predictions(rows, targets, risks, scores):
    check(sha(PARENT) == REFERENCE, "parent hash")
    folds, block, _, _ = targets
    prior = np.empty_like(block, dtype=float)
    for f in range(6):
        prior[folds == f] = block[folds != f].mean(0)
    with PARENT.open(newline="") as stream:
        for n, (row, old) in enumerate(zip(rows, csv.DictReader(stream), strict=True)):
            check(all(str(v) == old[k] for k, v in row.items()), "UID ordering")
            route, step = divmod(n, 3)
            row.update(direct=int(old["direct"]), Prior=prior[route, step], B=float(old["B"]),
                       J=float(expit(float(old["J_z"]))), R=float(expit(float(old["R_z"]))))
            for name, p in risks.items():
                row[name] = p[route, step]
            for name, z in scores.items():
                row[name+"_tile"] = int(z[route, step].argmax())


def cross(out, base, index, rows, scores, truth):
    choices = []
    for i, item in enumerate(index):
        with np.load(base/item["uid"]/"sensor.npz", allow_pickle=False) as f:
            rec = retain(patches(f["depth"], f["poses"]), f["poses"], 6000)
            paths = f["paths"]
        for j, path in enumerate(paths):
            n = 6*i+j
            row = rows[n]
            for banned in (-1, row["direct"]//100):
                mask = np.arange(300)//100 != banned
                r = dict(case=n, banned=banned)
                for name in COMPARE:
                    logits = scores[name][n//3, n%3]
                    r[name] = int(np.where(mask, logits, -np.inf).argmax())
                    chosen = select_tile(rec, path, mask, logits)
                    r[name+"_indexed"] = -1 if chosen is None else chosen
                choices.append(r)
    write(out/"address.csv", choices)
    write(out/"predictions.csv", rows)
    for i, item in enumerate(index):
        with np.load(base/item["uid"]/"sensor.npz", allow_pickle=False) as f:
            depth, poses, paths = f["depth"], f["poses"], f["paths"]
        for j, path in enumerate(paths):
            n = 6*i+j
            row = rows[n]
            cache = {}

            def gap(k):
                if k not in cache:
                    check(0 <= k < 300, "tile range")
                    cache[k] = verify(depth, poses, path, k)
                    check((cache[k] < -EPS) == truth[n//3, n%3, k], "replayed label")
                return cache[k]

            for name in scores:
                row[name+"_gap"] = gap(row[name+"_tile"])
            for r in choices[n*2:n*2+2]:
                for name, k in list(r.items())[2:]:
                    check(k == -1 or k//100 != r["banned"], "slot")
                    r[name+"_gap"] = None if k == -1 else gap(k)
    write(out/"cases.csv", rows)
    write(out/"cross.csv", choices)


def main(out, base, archive, run, pin):
    check(sha(run/"done.json") == pin and (run/"exit").read_text().strip() == "0", "fit receipt")
    log = json.loads((run/"done.json").read_text())
    for name, tag in log["files"].items():
        check(sha(run/name) == tag, "fit integrity")
    index, rows, data, targets = inputs(base, archive, log["parent"])
    check(log["keys"] == [item["uid"] for item in index], "binding")
    risks, scores, errors = replay(run, data, targets[0])
    print("replay", max(errors.values()), flush=True)
    predictions(rows, targets, risks, scores)
    cross(out, base, index, rows, scores, targets[-1])
    store(out/"done.json", dict(errors=errors, parent=pin, files={f: sha(out/f) for f in
                               ("predictions.csv", "address.csv", "cases.csv", "cross.csv")}))


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:5]), sys.argv[5])

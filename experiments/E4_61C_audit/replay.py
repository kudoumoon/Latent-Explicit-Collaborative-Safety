"""CPU-only numerical replay and paired readout interventions on the frozen development set."""
import csv
import json
from pathlib import Path
import sys

import numpy as np
from scipy.special import expit, softmax
import torch

from experiments.E4_52_history_binding.protocol import check, sha, store
from experiments.E4_59_recheck.train import write
from .factor import MODES, SHARED, load


def affine(t, p, field):
    return t @ p[field+"weight"].T + p[field+"bias"]


def join(p, c, local, where=None):
    latent = np.tanh(local+c[:, :, None])
    score = affine(latent if where is None else where, p, "where.")[..., 0]
    pool = (softmax(score, axis=-1)[..., None]*latent).sum(2)
    z = affine(np.concatenate([c, pool], -1), p, "risk.")[..., 0]
    return 1-np.cumprod(expit(-z), 1), np.maximum.accumulate(score, 1)


def forward(mode, p, h, x):
    if mode in SHARED:
        c, local = affine(h, p, "context."), affine(x, p, "local.")
        where = None
        if mode == "Separate":
            where = np.tanh(affine(x, p, "where_local.") +
                            affine(h, p, "where_context.")[:, :, None])
        return join(p, c, local, where)
    if mode == "Single":
        z = affine(h, p, "")[..., 0]
    else:
        if mode == "Mean":
            h = h.cumsum(1)/np.arange(1, 4)[None, :, None]
        a = p["risk.weight"][0, :len(p["context.bias"])]
        z = h @ (a @ p["context.weight"]) + (a @ p["context.bias"]+p["risk.bias"][0])
    return (expit(z) if mode in ("Mean", "Last") else 1-np.cumprod(expit(-z), 1)), None


def edges(rows, test, block, onset):
    for a, i in enumerate(test):
        r = rows[3*i]
        for b, j in enumerate(test):
            s = rows[3*j]
            if any(r[k] != s[k] for k in ("layout", "panel", "path")):
                continue
            changes = [k for k in (0, 1) if r["state"][k] != s["state"][k]]
            if len(changes) != 1:
                continue
            k = changes[0]
            for t in (1, 2):
                flip = block[i, t] and not block[j, t]
                control = onset[i, t] and onset[j, t] and k != t-1
                if flip or control:
                    check(not flip or onset[i, k+1], "changed object")
                    yield a, b, t, k, "flip" if flip else "control"


def exchange(rows, test, data, targets, state, ref):
    h, w, z = data
    _, block, onset, witness = targets
    mu, rms, m, s = (v.numpy() for v in state["norm"])
    p = {n: v.numpy() for n, v in state["model"].items()}
    c = affine((h[test]-mu)/rms, p, "context.")
    local = affine((np.concatenate((w[test], z[0, test]), -1)-m)/s, p, "local.")
    pairs = list(edges(rows, test, block, onset))
    for start in range(0, len(pairs), 32):
        chunk = pairs[start:start+32]
        a, b = (np.array(v) for v in list(zip(*chunk))[:2])
        check(np.array_equal(w[test[a]], w[test[b]]), "window differs")
        hx = join(p, c[a], local[b])
        xh = join(p, c[b], local[a])
        for u, (left, right, t, k, kind) in enumerate(chunk):
            i, j = test[left], test[right]
            row = dict(case=3*i+t, donor=3*j+t, kind=kind, changed=k)
            for key, (risk, loc), n in (("both", ref, left), ("context", hx, u),
                                       ("local", xh, u), ("neither", ref, right)):
                tile = int(loc[n, t].argmax())
                row[key] = risk[n, t]
                row[key+"_tile"] = tile
                row[key+"_hit"] = int(witness[i, t, tile])
            yield row


def main(out, base, archive, previous, run, pin):
    check(sha(run/"done.json") == pin and (run/"exit").read_text().strip() == "0", "fit")
    for file, digest in json.loads((run/"done.json").read_text())["files"].items():
        check(sha(run/file) == digest, "fit hash")
    _, rows, data, targets = load(base, archive, previous)
    folds, _, _, witness = targets
    h, w, z = data
    fits = torch.load(run/"weights.pt", map_location="cpu", weights_only=True)
    prior = torch.load(previous/"weights.pt", map_location="cpu", weights_only=True)
    with np.load(run/"risk.npz") as a, np.load(run/"location.npz") as b:
        risks, loc = dict(a), dict(b)
    errors, swaps, counts = {}, [], {}
    for f in range(6):
        test = np.flatnonzero(folds == f)
        for mode in MODES+("originalAV", "originalContext"):
            name = mode.removeprefix("original")
            state = (prior if name != mode else fits)[name+str(f)]
            check(np.array_equal(state["train"].numpy(), np.flatnonzero(folds != f)), "split")
            mu, rms, m, s = (v.numpy() for v in state["norm"])
            p = {n: v.numpy() for n, v in state["model"].items()}
            counts[mode] = sum(v.size for v in p.values())
            x = (np.concatenate((w[test], z[0, test]), -1)-m)/s if name in SHARED else None
            r, l = forward(name, p, (h[test]-mu)/rms, x)
            for key, got, expected in (("p", r, risks), ("tile", l, loc)):
                if got is not None:
                    err = float(np.max(np.abs(got-expected[name][test])))
                    check(err < 1e-8, "replay "+mode+key)
                    errors[mode+str(f)+key] = err
            if l is not None:
                check(np.array_equal(l.argmax(2), loc[name][test].argmax(2)), "tile identity")
            if mode == "originalAV":
                swaps.extend(exchange(rows, test, data, targets, state, (r, l)))
        print(f, len(swaps), max(errors.values()), flush=True)
    check(len(errors) == 90 and sum(v["kind"] == "flip" for v in swaps) == 1344, "coverage")
    old = Path("docs/goal/E4_61/data/cases.csv")
    check(sha(old) == "229b36d33ca219fef12a78127a2246917934e2d7e78e61fd6bc0ec132101987e", "table")
    with old.open() as stream:
        for n, (r, v) in enumerate(zip(rows, csv.DictReader(stream), strict=True)):
            check(all(str(val) == v[k] for k, val in r.items()), "binding")
            i, t = divmod(n, 3)
            for key in MODES:
                r[key] = risks[key][i, t]
            for key in SHARED:
                tile = int(loc[key][i, t].argmax())
                r[key+"_tile"] = tile
                r[key+"_hit"] = int(witness[i, t, tile])
            check(all(abs(float(v[key])-r[key]) < 1e-8 for key in ("AV", "Context"))
                  and int(v["AV_tile"]) == r["AV_tile"], "prior")
    write(out/"prediction.csv", rows)
    write(out/"swap.csv", swaps)
    store(out/"done.json", dict(parent=pin, errors=errors, counts=counts,
                                files={n: sha(out/n) for n in ("prediction.csv", "swap.csv")}))


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:6]), sys.argv[6])

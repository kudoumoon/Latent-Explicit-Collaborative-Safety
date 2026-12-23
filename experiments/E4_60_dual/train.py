"""Split risk and localization supervision without changing the E4.59 input or folds."""
import csv
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

from experiments.E4_52_history_binding.protocol import check, sha, store
from experiments.E4_53_segment.capture import telemetry
from experiments.E4_59_recheck.physical import EPS
from experiments.E4_59_recheck.train import PIN, head, load, select_inputs, write
from experiments.E4_59_recheck.attribution import FIRST

ARMS = ("J", "R", "L", "W", "X")
PARENT = Path("docs/goal/E4_59/data/cases.csv")
CASES = "b596a3c25ddccb0cd0984ee296fe125735fc7b2d140c8ec895a4eb0a4927b95b"
B33 = Path("docs/goal/E4_58/data/predictions.csv")
BPIN = "0e24a45cbfc3be22b023d43f87a772460aaa57c8568d086ecfdc63153b47b026"


def align(rows, reference):
    def key(r):
        return tuple(str(r[k]) for k in ("panel", "layout", "state", "path", "end_m"))
    lookup = {}
    for row in reference:
        k = key(row)
        check(k not in lookup, "duplicate B33 reference")
        lookup[k] = row
    aligned = []
    for row in rows:
        k = key(row)
        check(k in lookup, "missing B33 reference")
        aligned.append(lookup.pop(k))
    check(not lookup, "extra B33 reference")
    return aligned


def bind(base, first):
    check(sha(base/"prepared.json") == PIN and sha(first/"done.json") == FIRST and
          (base/"exit").read_text().strip() == (first/"exit").read_text().strip() == "0",
          "parent receipt")
    for name, digest in json.loads((first/"done.json").read_text())["files"].items():
        check(sha(first/name) == digest, "parent evidence")
    check(sha(PARENT) == sha(first/"cases.csv") == CASES and sha(B33) == BPIN, "reference")
    index, rows, x = load(base)
    with PARENT.open() as f, B33.open() as b:
        for j, (r, ref, old) in enumerate(zip(rows, csv.DictReader(f), align(rows, csv.DictReader(b)), strict=True)):
            check(all(str(v) == ref[k] for k, v in r.items()), "case binding")
            check(all(str(r[k]) == old[k] for k in r if k != "uid"), "B33 case binding")
            check(int(ref["direct_tile"]) == x["direct"][j] and x["direct"][j] >= 0, "V3 source")
            r.update(direct=int(ref["direct_tile"]), B=float(old["B"]), v3=ref["v3"])
    return index, rows, x


def design(x, name):
    m = "W" if name == "W" else "WP"
    a = select_inputs(x, m)
    if name == "X":
        a[..., 9:] = x["pair"].reshape(-1, 2, 3, 300, 4)[:, ::-1].reshape(-1, 300, 4)
    return a


def loss(z, which, labels, rate=None):
    if which == "R":
        return F.binary_cross_entropy_with_logits(z.amax(1), labels)
    check(which in ("L", "W", "X"), "not a retrieval arm")
    return .5*((F.softplus(-z)*labels).mean()/rate + (F.softplus(z)*(1-labels)).mean()/(1-rate))


def fit(name, fold, tr, data, label):
    a = data[tr]
    mu, std = a.mean((0, 1)), a.std((0, 1), correction=0)
    check(bool(((std > 0) | (a.abs().amax((0, 1)) == 0)).all()), "constant nonzero")
    scale = torch.where(std > 0, std, 1.)
    a = (a-mu)/scale
    y = torch.tensor(label[tr], device="cuda", dtype=torch.double)
    rate = y.mean()
    check(0 < rate.item() < 1, "label support")
    model = head(fold).cuda()
    optimizer = torch.optim.Adam(model.parameters(), lr=.01, foreach=False)
    rng = np.random.default_rng(459+fold)
    history = []
    for epoch in range(12):
        values = []
        for ix in torch.from_numpy(rng.permutation(len(tr))).cuda().reshape(-1, 120):
            optimizer.zero_grad(set_to_none=True)
            objective = loss(model(a[ix]).squeeze(-1), name, y[ix], rate)
            objective.backward()
            optimizer.step()
            values.append(objective.detach())
        history.append(torch.stack(values).mean().item())
    check(np.isfinite(history).all(), "loss")
    weights = dict(model={k: v.cpu() for k, v in model.state_dict().items()},
                   mu=mu.cpu(), scale=scale.cpu(), train=torch.from_numpy(tr))
    return weights, history


@torch.no_grad()
def predict(params, fold, data):
    net = head(fold)
    net.load_state_dict(params["model"])
    z = net.eval().cuda()((data-params["mu"].cuda())/params["scale"].cuda()).squeeze(-1)
    check(bool(z.isfinite().all()), "invalid prediction")
    return z.cpu().numpy()


def choices(scores, direct):
    check(scores.shape == (len(direct), 300) and np.all((0 <= direct) & (direct < 300)),
          "slots")
    mask = np.arange(300)[None, :]//100 == direct[:, None]//100
    return scores.argmax(1), np.where(mask, -np.inf, scores).argmax(1)


def main(out, base, first):
    torch.use_deterministic_algorithms(True)
    torch.cuda.set_per_process_memory_fraction(
        int(os.environ["CAP_MIB"])*2**20/torch.cuda.get_device_properties(0).total_memory)
    index, rows, x = bind(base, first)
    fold_id = np.array([r["fold"] for r in rows])
    y = np.array([r["block"] for r in rows])
    labels = []
    for rec in index:
        with np.load(base/rec["uid"]/"supervision.npz", allow_pickle=False) as a:
            labels.append(a["gaps"] < -EPS)
    local = np.concatenate(labels)
    original = torch.load(first/"weights.pt", weights_only=True, map_location="cpu")
    params, fits, output = {}, [], {}
    for name in ARMS:
        data = torch.from_numpy(design(x, name)).cuda()
        scores = np.full((len(rows), 300), np.nan)
        for fold in range(6):
            tr, te = np.flatnonzero(fold_id != fold), np.flatnonzero(fold_id == fold)
            par = original[f"WP{fold}"]
            check(len(te) == 432 and len(tr) == 2160 and np.array_equal(par["train"].numpy(), tr),
                  "layout split")
            if name != "J":
                start = time.monotonic()
                par, history = fit(name, fold, tr, data, y if name == "R" else local)
                fits.append(dict(model=name, fold=fold, losses=history, seconds=time.monotonic()-start))
            params[name+str(fold)] = par
            scores[te] = predict(par, fold, data[te])
        check(np.isfinite(scores).all(), "coverage")
        top, other = choices(scores, x["direct"])
        for i, r in enumerate(rows):
            r[name+"_tile"] = int(top[i])
            r[name+"_z"] = float(scores[i, top[i]])
            r[name+"_alt"] = int(other[i])
        if name == "J":
            with PARENT.open() as f:
                for r, ref in zip(rows, csv.DictReader(f), strict=True):
                    check(int(ref["WP_tile"]) == r["J_tile"] and
                          abs(float(ref["WP_z"])-r["J_z"]) < 1.e-10, "joint replay")
        output[name] = scores
        print(name, len(fits), torch.cuda.max_memory_allocated(), flush=True)
    check(len(params) == 30 and len(fits) == 24, "model count")
    write(out/"selection.csv", rows)
    store(out/"fits.json", fits)
    with (out/"weights.pt").open("xb") as f:
        torch.save(params, f)
    with (out/"logits.npz").open("xb") as f:
        np.savez(f, **output)
    store(out/"done.json", dict(parent=FIRST, pin=PIN, peak=torch.cuda.max_memory_allocated(),
                                reserved=torch.cuda.max_memory_reserved(), files={n: sha(out/n)
                                for n in ("selection.csv", "fits.json", "weights.pt", "logits.npz")}))


if __name__ == "__main__":
    with telemetry(Path(sys.argv[1])):
        main(*map(Path, sys.argv[1:]))

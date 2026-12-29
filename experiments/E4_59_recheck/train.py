"""A shared local witness logit. Held depth is not read by the selection function."""
import csv
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from experiments.E4_52_history_binding.protocol import check, sha, store
from experiments.E4_53_segment.capture import telemetry
from experiments.E4_53_segment.scene import truth, make_layout, LENGTHS, STATES
from experiments.E4_53_segment.pack import key
from .physical import EPS, verify

HEADS = ("W", "WP", "G", "GM", "GS", "GP", "GR")
TESTS = ("swap", "roll")
METHODS = HEADS + TESTS + ("direct", "mass")
PIN = "c5d676ca3a6b1345346637c0bb206d40c37bda5d97c94ae1c67913313c9976ae"


def load(base):
    index = json.loads((base/"prepared.json").read_text())["records"]
    expected = [(p, i, s) for p in ("warp", "uniform") for i in range(455101, 455125)
                for s in STATES]
    check(len(index) == 432, "census")
    data = []
    rows = []
    for item, (p, i, s) in zip(index, expected, strict=True):
        uid = key("e455/"+p, f"{i}-{s}")
        check((item["panel"], item["layout"], item["state"], item["uid"]) == (p, i, s, uid),
              "bad history key")
        folder = base/uid
        for f, pin in item["files"].items():
            check(sha(folder/f) == pin, "corrupt "+f)
        with np.load(folder/"features.npz", allow_pickle=False) as a:
            data.append(dict(a))
        labels = truth(make_layout(i), s)
        for direction, tag in enumerate("UV"):
            event = labels[direction]["target"]
            for j, end in enumerate(LENGTHS):
                rows.append(dict(uid=uid, panel=p, layout=i, state=s, path=tag, end_m=end,
                                 fold=(i-455101) % 6, block=int(event <= j), onset=int(event == j)))
    x = {k: np.concatenate([a[k] for a in data]) for k in data[0]}
    check(all(np.isfinite(v).all() for v in x.values()), "nonfinite map")
    check(x["g"].shape == (2592, 300, 8) and x["pair"].shape == (2592, 300, 4), "features")
    return index, rows, x


def select_inputs(x, m):
    parts = [x["w"], x["g"] if m not in ("W", "WP") else np.zeros_like(x["g"])]
    if m in ("WP", "GP"):
        last = x["pair"]
    elif m in ("GR", "swap"):
        last = x["pair"].reshape(-1, 2, 3, 300, 4)[:, ::-1].reshape(-1, 300, 4)
    elif m == "roll":
        last = np.roll(x["pair"].reshape(-1, 3, 10, 10, 4), 5, 3).reshape(-1, 300, 4)
    elif m == "GM":
        last = x["marginal"]
    elif m == "GS":
        last = x["shifted"]
    else:
        check(m in ("W", "G"), "unknown control")
        last = np.zeros_like(x["pair"])
    return np.concatenate([*parts, last], -1)


def head(fold):
    torch.manual_seed(459+fold)
    return nn.Sequential(nn.Linear(13, 16, dtype=torch.double), nn.SiLU(),
                         nn.Linear(16, 1, dtype=torch.double))


def objective(scores, danger, witness, rate):
    risk = F.binary_cross_entropy_with_logits(scores.amax(1), danger)
    pos = (F.softplus(-scores)*witness).mean()/rate
    neg = (F.softplus(scores)*(1-witness)).mean()/(1-rate)
    return risk + .5*(pos+neg)


def learn(features, y, points, fold, indices):
    tr = torch.as_tensor(indices, device="cuda")
    train = features[tr]
    mu = train.mean((0, 1))
    std = train.std((0, 1), correction=0)
    # Disabled channels are exactly zero in ablations.
    check(bool(((std > 0) | (train.abs().amax((0, 1)) == 0)).all()), "constant active feature")
    scale = torch.where(std > 0, std, 1.)
    train = (train-mu)/scale
    rd = torch.tensor(y[indices], dtype=torch.double, device="cuda")
    labels = torch.tensor(points[indices], dtype=torch.double, device="cuda")
    rate = labels.mean()
    check(0 < rate.item() < 1, "no local label variation")
    model = head(fold).cuda()
    optim = torch.optim.Adam(model.parameters(), lr=.01, foreach=False)
    order = np.random.default_rng(459+fold)
    losses = []
    for epoch in range(12):
        batches = torch.from_numpy(order.permutation(len(indices))).cuda().reshape(-1, 120)
        values = []
        for ix in batches:
            optim.zero_grad(set_to_none=True)
            scores = model(train[ix]).squeeze(-1)
            loss = objective(scores, rd[ix], labels[ix], rate)
            loss.backward()
            optim.step()
            values.append(loss.detach())
        losses.append(torch.stack(values).mean().item())
    check(np.isfinite(losses).all(), "loss")
    return model.eval(), mu, scale, losses


@torch.no_grad()
def choose(x, model, mu, scale):
    z = model((x-mu)/scale).squeeze(-1)
    check(bool(z.isfinite().all()), "held logits")
    val, idx = z.max(1)
    return val.cpu().numpy(), idx.cpu().numpy()


def train(out, base, index, rows, x):
    # Local targets enter only the corresponding training indices in learn().
    targets = []
    for item in index:
        with np.load(base/item["uid"]/"supervision.npz", allow_pickle=False) as a:
            targets.append(a["gaps"] < -EPS)
    targets = np.concatenate(targets)
    y = np.array([r["block"] for r in rows])
    folds = np.array([r["fold"] for r in rows])
    trained, fits = {}, []
    for j, r in enumerate(rows):
        r["direct_tile"] = int(x["direct"][j])
        r["mass_tile"] = int(np.argmax(x["w"][j, :, 0]))
    for m in HEADS:
        features = torch.from_numpy(select_inputs(x, m)).cuda()
        for fold in range(6):
            tr, te = np.flatnonzero(folds != fold), np.flatnonzero(folds == fold)
            check((len(tr), len(te), y[tr].sum()) == (2160, 432, 640), "partition")
            t = time.monotonic()
            model, mu, scale, losses = learn(features, y, targets, fold, tr)
            trained[m+str(fold)] = dict(model=model.cpu().state_dict(), mu=mu.cpu(),
                                        scale=scale.cpu(), train=torch.from_numpy(tr))
            model.cuda()
            for name in ((m,)+TESTS if m == "GP" else (m,)):
                held = features[te] if name == m else torch.from_numpy(select_inputs(x, name)[te]).cuda()
                z, ids = choose(held, model, mu, scale)
                for j, val, tile in zip(te, z, ids, strict=True):
                    rows[j][name+"_z"] = float(val)
                    rows[j][name+"_tile"] = int(tile)
            seconds = time.monotonic()-t
            fits.append(dict(name=m, fold=fold, losses=losses, seconds=seconds))
            print(m, fold, round(seconds, 2), torch.cuda.max_memory_allocated(), flush=True)
    check(len(trained) == 42, "fit count")
    with (out/"weights.pt").open("xb") as f:
        torch.save(trained, f)
    store(out/"fits.json", fits)
    write(out/"selected.csv", rows)


def write(path, rows):
    with path.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def evaluate(out, base, index, rows):
    check((out/"selected.csv").exists(), "must select first")
    costs = []
    for n, item in enumerate(index):
        folder = base/item["uid"]
        trace = json.loads((folder/"trace.json").read_text())
        with np.load(folder/"sensor.npz", allow_pickle=False) as f:
            depth, poses, paths = f["depth"], f["poses"], f["paths"]
        costs.append(dict(uid=item["uid"], sensor_bytes=depth.nbytes,
                          payload=trace["events"][-1]["payload"],
                          v3_ns=sum(e["update_ns"] for e in trace["events"])))
        with np.load(folder/"supervision.npz", allow_pickle=False) as f:
            gaps, full = f["gaps"], f["full"]
        for j, q in enumerate(trace["query"]):
            r = rows[6*n+j]
            r.update(v3=q["decision"], reason=q["reason"], gap=q["gap"], missing=q["missing"],
                     required=q["required"], full=full[j], budget=gaps[j].min())
            for m in METHODS:
                k = r[m+"_tile"]
                if k == -1:
                    check(m == "direct", "invalid empty selection")
                    r[m+"_gap"] = None
                    continue
                gap = verify(depth, poses, paths[j], k)
                check(abs(gap-gaps[j, k]) < 1.e-10, "block/point distance mismatch")
                r[m+"_gap"] = gap
    write(out/"cases.csv", rows)
    write(out/"cost.csv", costs)


def main(out, base):
    check((base/"exit").read_text().strip() == "0" and sha(base/"prepared.json") == PIN,
          "input binding")
    torch.cuda.set_per_process_memory_fraction(
        int(os.environ["CAP_MIB"])*2**20/torch.cuda.get_device_properties(0).total_memory)
    torch.use_deterministic_algorithms(True)
    index, rows, x = load(base)
    train(out, base, index, rows, x)
    evaluate(out, base, index, rows)
    store(out/"done.json", dict(pin=PIN, peak=torch.cuda.max_memory_allocated(),
                                reserved=torch.cuda.max_memory_reserved(),
                                files={f: sha(out/f) for f in ["weights.pt", "fits.json",
                                       "selected.csv", "cases.csv", "cost.csv"]}))


if __name__ == "__main__":
    output = Path(sys.argv[1])
    with telemetry(output):
        main(output, Path(sys.argv[2]))

"""Frozen-history AV experiment. All fits are by held layout, never by row."""
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F

from experiments.E4_52_history_binding.protocol import check, sha, store
from experiments.E4_53_segment.capture import telemetry
from experiments.E4_58_reader.gram import source, DIM
from experiments.E4_59_recheck.train import load, PIN
from experiments.E4_59_recheck.physical import EPS
from .implicit import Reader

ARMS = ("AV", "Shift", "Wrong", "Window", "Context", "Trajectory", "Uniform",
        "Detached", "Risk", "Locate")
EXTRA = ("SwapWeights", "FlatWeights")
WIDTH = 16


def inputs(base, archive, digest):
    check(sha(base/"prepared.json") == PIN and (base/"exit").read_text().strip() == "0", "sensor")
    check(sha(archive/"done.json") == digest and (archive/"exit").read_text().strip() == "0",
          "extraction receipt")
    meta = json.loads((archive/"done.json").read_text())
    check(sha(archive/"projection.npz") == meta["projection"] and len(meta["files"]) == 432
          and max(meta["checks"]) < 1e-10, "extract audit")
    index, rows, old = load(base)
    root, pack = source("s57prep")
    check(sha(root/"fields.npz") == pack["sha"], "B33 version")
    with np.load(root/"fields.npz", allow_pickle=False) as f:
        ids = f["ids"].tolist()
        raw = f["test0"].reshape(432, 6, DIM)
    keys = [r["uid"] for r in index]
    check(len(ids) == len(set(ids)) == 432 and set(ids) == set(keys) == set(meta["files"]), "keys")
    hidden = raw[[ids.index(k) for k in keys]].reshape(864, 3, DIM)
    pair = np.empty((2, 432, 6, 300, 48), dtype=np.float64)
    labels = []
    for i, uid in enumerate(keys):
        file = archive/(uid+".npz")
        check(sha(file) == meta["files"][uid], "AV sample hash")
        with np.load(file, allow_pickle=False) as f:
            z = f["pair"]
            check(z.shape == (2, 6, 300, 48) and z.dtype == np.float64, "pair schema")
            pair[:, i] = z
        with np.load(base/uid/"supervision.npz", allow_pickle=False) as f:
            labels.append(f["gaps"] < -EPS)
    witness = np.stack(labels).reshape(864, 3, 300)
    window = old["w"].reshape(864, 3, 300, 1).copy()
    window[:, 1:] = np.diff(window, axis=1)
    check(all(x.dtype == np.float64 and np.isfinite(x).all() for x in (pair, hidden, window)), "FP64")
    block, onset, fold = [np.array([r[k] for r in rows]).reshape(-1, 3)
                          for k in ("block", "onset", "fold")]
    check(np.array_equal(onset.cumsum(1), block) and np.array_equal(witness.any(2), block)
          and (fold == fold[:, :1]).all(), "prefix supervision")
    return index, rows, (hidden, window, pair.reshape(2, 864, 3, 300, 48)), (
        fold[:, 0], block, onset, witness)


def features(data, arm, tr):
    hidden, w, pair = data
    z = pair[int(arm == "Shift")]
    if arm == "Wrong":
        z = z.reshape(-1, 2, 3, 300, 48).flip(1).flatten(0, 1)
    mu = hidden[tr].mean((0, 1))
    rms = (hidden[tr]-mu).square().sum(-1).mean().sqrt()
    h = (hidden-mu)/rms
    x = torch.cat((w, z), -1)
    mean, std = x[tr].mean((0, 1, 2)), x[tr].std((0, 1, 2), correction=0)
    check(bool((std > 0).all() & (rms > 0)), "degenerate training feature")
    x = (x-mean)/std
    if arm in ("Window", "Context", "Trajectory"):
        x[..., 1:] = 0.
    if arm == "Context":
        x.zero_()
    if arm == "Trajectory":
        h.zero_()
    return h, x, [v.cpu() for v in (mu, rms, mean, std)]


def predict(model, h, x, arm):
    ctx = model.context(h)
    latent = torch.tanh(model.local(x) + ctx.unsqueeze(2))
    score = model.where(latent).squeeze(-1)
    # Explicit last-on-tie prefix maximum avoids a scatter backward on CUDA.
    peak = [score[:, 0]]
    for step in (1, 2):
        peak.append(torch.where(score[:, step] >= peak[-1], score[:, step], peak[-1]))
    ranked = torch.stack(peak, dim=1)
    weights = score
    if arm == "SwapWeights":
        weights = score.unflatten(0, (-1, 2)).flip(1).flatten(0, 1)
    if arm in ("Uniform", "FlatWeights"):
        weights = torch.zeros_like(score)
    pooled = (latent * weights.softmax(-1).unsqueeze(-1)).sum(2)
    if arm in ("Detached", "Context"):
        pooled = torch.zeros_like(pooled)
    logit = model.risk(torch.cat([ctx, pooled], -1)).squeeze(-1)
    return logit, ranked


def objective(logit, ranked, arm, y, valid, target, rate):
    loss = logit.new_zeros(())
    if arm != "Locate":
        raw = F.binary_cross_entropy_with_logits(logit, y, reduction="none")
        loss = loss + (raw*valid).sum()/valid.sum()
    if arm not in ("Risk", "Context"):
        loss = loss + .5*((F.softplus(-ranked)*target).mean()/rate +
                          (F.softplus(ranked)*(1-target)).mean()/(1-rate))
    return loss


def paired_routes(indices):
    return (len(indices) % 2 == 0 and not (indices[::2] % 2).any()
            and np.array_equal(indices[::2]+1, indices[1::2]))


def train(out, base, archive, digest):
    torch.use_deterministic_algorithms(True)
    torch.cuda.set_per_process_memory_fraction(
        int(os.environ["CAP_MIB"])*2**20/torch.cuda.get_device_properties(0).total_memory)
    index, _, data, (folds, block, onset, witness) = inputs(base, archive, digest)
    raw = tuple(torch.from_numpy(x).cuda() for x in data)
    y, valid, target = [torch.tensor(x, dtype=torch.double, device="cuda") for x in
                        (onset, 1-block+onset, witness)]
    risks = {m: np.full((864, 3), np.nan) for m in ARMS+EXTRA if m != "Locate"}
    locations = {m: np.full((864, 3, 300), np.nan) for m in ARMS if m != "Context"}
    params, history = {}, {}
    for f in range(6):
        tr, te = [np.flatnonzero(z) for z in (folds != f, folds == f)]
        check((len(tr), len(te), int(valid[tr].sum()), int(y[tr].sum())) == (720, 144, 1920, 400)
              and paired_routes(te) and paired_routes(tr), "fold")
        rate = target[tr].mean()
        for arm in ARMS:
            torch.manual_seed(461+f)
            rng = np.random.default_rng(461+f)
            model = Reader(DIM, 49, WIDTH).double().cuda()
            opt = torch.optim.Adam(model.parameters(), lr=.01, foreach=False)
            h, x, norm = features(raw, arm, tr)
            losses = []
            for epoch in range(12):
                items = []
                for ix in rng.permutation(tr).reshape(-1, 40):
                    opt.zero_grad(set_to_none=True)
                    logit, ranked = predict(model, h[ix], x[ix], arm)
                    loss = objective(logit, ranked, arm, y[ix], valid[ix], target[ix], rate)
                    loss.backward()
                    opt.step()
                    items.append(loss.detach())
                losses.append(float(torch.stack(items).mean()))
            name = arm+str(f)
            check(np.isfinite(losses).all(), "divergence")
            params[name] = dict(model=model.cpu().state_dict(), norm=norm, train=torch.from_numpy(tr))
            history[name] = losses
            with torch.no_grad():
                # Keep saved CPU weights independent of evaluation transfers.
                probe = Reader(DIM, 49, WIDTH).double()
                probe.load_state_dict(params[name]["model"])
                probe.cuda()
                for key in ((arm,)+EXTRA if arm == "AV" else (arm,)):
                    logits, scores = predict(probe, h[te], x[te], key)
                    if key in risks:
                        risks[key][te] = -torch.expm1(F.logsigmoid(-logits).cumsum(1)).cpu().numpy()
                    if key in locations:
                        locations[key][te] = scores.cpu().numpy()
            print(name, losses[-1], torch.cuda.max_memory_allocated(),
                  torch.cuda.max_memory_reserved(), flush=True)
            del model, opt, h, x, probe
    torch.save(params, out/"weights.pt")
    store(out/"fit.json", history)
    for filename, values in (("risk.npz", risks), ("location.npz", locations)):
        check(all(np.isfinite(x).all() for x in values.values()), "incomplete predictions")
        with (out/filename).open("xb") as stream:
            np.savez(stream, **values)
    store(out/"done.json", dict(parent=digest, keys=[v["uid"] for v in index],
                                files={n: sha(out/n) for n in ("weights.pt", "fit.json", "risk.npz",
                                                                "location.npz")}))


if __name__ == "__main__":
    with telemetry(Path(sys.argv[1])):
        train(*map(Path, sys.argv[1:4]), sys.argv[4])

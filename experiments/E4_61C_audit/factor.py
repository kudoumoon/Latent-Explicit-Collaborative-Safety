"""Single-change refits and identity anchors on the original six layout folds."""
import copy
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from experiments.E4_52_history_binding.protocol import check, sha, store
from experiments.E4_53_segment.capture import telemetry
from experiments.E4_61_exchange.train import (DIM, WIDTH, Reader, inputs, features, objective,
                                             paired_routes, predict)

MODES = ("Context", "Single", "AtRisk", "Prefix", "Mean", "Last", "AV", "Separate", "Stop")
SHARED = ("AV", "Separate", "Stop")
PIN = "36930b071578f946b1f67a3a0d1197852438c1550b0ca59ab81205f4342c6076"
FITS = "de37eb8be10059c3089778054db0d5ac46ae1b370e4ffd2bbdf3d4b078172b84"
RISK = "9559ca532932eaa84b00a96d9601803ea48dcb92f8ba4722019e7808329e605c"
LOC = "a59776357f72ec0cef6a5bc5afbe56483309613ac108e641c083a9c353e7933a"


def fold_linear(head):
    # Context has no nonlinearity between its two active projections.
    layer = nn.Linear(head.context.in_features, 1).to(head.context.weight)
    with torch.no_grad():
        left = head.risk.weight[:, :head.context.out_features]
        layer.weight.copy_(left @ head.context.weight)
        layer.bias.copy_(left @ head.context.bias + head.risk.bias)
    return layer


def create(mode, dim=DIM, size=49):
    model = Reader(dim, size, WIDTH).double()
    if mode == "Single":
        return fold_linear(model)
    if mode == "Separate":
        model.where_context = copy.deepcopy(model.context)
        model.where_local = copy.deepcopy(model.local)
    return model


def head(model, h, x, mode):
    if mode == "Single":
        return model(h).squeeze(-1), None
    if mode == "Mean":
        h = h.cumsum(1)/h.new_tensor([1., 2., 3.])[None, :, None]
    if mode in ("AV", "Context"):
        return predict(model, h, x, mode)
    ctx = model.context(h)
    if mode not in SHARED:
        return model.risk(torch.cat((ctx, torch.zeros_like(ctx)), -1)).squeeze(-1), None
    latent = torch.tanh(model.local(x)+ctx.unsqueeze(2))
    separate = mode == "Separate"
    where = (torch.tanh(model.where_local(x)+model.where_context(h).unsqueeze(2))
             if separate else latent)
    scores = model.where(where).squeeze(-1)
    weights = scores.softmax(2)
    if mode == "Stop":
        weights = weights.detach()
    pool = (latent*weights.unsqueeze(-1)).sum(2)
    z = model.risk(torch.cat([ctx, pool], -1)).squeeze(-1)
    peak = [scores[:, 0]]
    for t in (1, 2):
        peak.append(torch.where(scores[:, t] >= peak[-1], scores[:, t], peak[-1]))
    return z, torch.stack(peak, 1)


def probability(logits, mode):
    if mode in ("Mean", "Last"):
        return logits.sigmoid()
    return -torch.expm1(F.logsigmoid(-logits).cumsum(1))


def loss(z, loc, mode, y, valid, target, rate):
    if mode in ("Mean", "Last"):
        return F.binary_cross_entropy_with_logits(z, y.cumsum(1))
    if mode == "Prefix":
        log_free = F.logsigmoid(-z).cumsum(1)
        obs = y.cumsum(1)
        return -torch.where(obs > 0, torch.log(-torch.expm1(log_free)), log_free).mean()
    return objective(z, loc, "AV" if mode in SHARED else "Context", y, valid, target, rate)


def load(base, archive, previous):
    for file, pin in (("weights.pt", FITS), ("risk.npz", RISK), ("location.npz", LOC)):
        check(sha(previous/file) == pin, "E4.61 model hash")
    check((previous/"exit").read_text().strip() == "0", "previous run")
    return inputs(base, archive, PIN)


def main(out, base, archive, previous):
    torch.use_deterministic_algorithms(True)
    torch.cuda.set_per_process_memory_fraction(
        int(os.environ["CAP_MIB"])*2**20/torch.cuda.get_device_properties(0).total_memory)
    _, _, data, (folds, block, onset, witness) = load(base, archive, previous)
    raw = tuple(torch.from_numpy(x).cuda() for x in data)
    y, valid, target = [torch.tensor(v, device="cuda", dtype=torch.double) for v in
                        (onset, 1-block+onset, witness)]
    saved, history = {}, {}
    risks = {m: np.full((864, 3), np.nan) for m in MODES}
    tiles = {m: np.full((864, 3, 300), np.nan) for m in SHARED}
    for f in range(6):
        tr, te = [np.flatnonzero(v) for v in (folds != f, folds == f)]
        check(len(tr) == 720 and len(te) == 144 and paired_routes(tr) and paired_routes(te)
              and int(y[tr].sum()) == 400 and int(valid[tr].sum()) == 1920, "fold")
        rate = target[tr].mean()
        for mode in MODES:
            torch.manual_seed(461+f)
            rng = np.random.default_rng(461+f)
            model = create(mode).cuda()
            opt = torch.optim.Adam(model.parameters(), lr=.01, foreach=False)
            h, x, norm = features(raw, "AV" if mode in SHARED else "Context", tr)
            if mode == "AtRisk":
                vec = raw[0][tr][valid[tr] > 0]
                mu = vec.mean(0)
                rms = (vec-mu).square().sum(1).mean().sqrt()
                h = (raw[0]-mu)/rms
                norm[:2] = [mu.cpu(), rms.cpu()]
                del vec
            losses = []
            for epoch in range(12):
                items = []
                for ix in rng.permutation(tr).reshape(-1, 40):
                    opt.zero_grad(set_to_none=True)
                    logits, scores = head(model, h[ix], x[ix], mode)
                    value = loss(logits, scores, mode, y[ix], valid[ix], target[ix], rate)
                    value.backward()
                    opt.step()
                    items.append(value.detach())
                losses.append(float(torch.stack(items).mean()))
            check(np.isfinite(losses).all(), "nonfinite loss")
            name = mode+str(f)
            history[name] = losses
            with torch.no_grad():
                logits, loc = head(model, h[te], x[te], mode)
                risks[mode][te] = probability(logits, mode).cpu().numpy()
                if mode in SHARED:
                    tiles[mode][te] = loc.cpu().numpy()
            saved[name] = dict(model=model.cpu().state_dict(), norm=norm, train=torch.from_numpy(tr))
            print(name, losses[-1], torch.cuda.max_memory_allocated(),
                  torch.cuda.max_memory_reserved(), flush=True)
            del model, opt, h, x, logits, loc, scores
    torch.save(saved, out/"weights.pt")
    store(out/"fit.json", history)
    for file, values in (("risk.npz", risks), ("location.npz", tiles)):
        check(all(np.isfinite(z).all() for z in values.values()), "coverage")
        with (out/file).open("xb") as stream:
            np.savez(stream, **values)
    with np.load(previous/"risk.npz") as prior, np.load(previous/"location.npz") as old:
        errors = [float(abs(prior[k]-risks[k]).max()) for k in ("Context", "AV")]
        errors.append(float(abs(old["AV"]-tiles["AV"]).max()))
    print("anchor", errors, flush=True)
    check(max(errors) < 1e-8, "anchor mismatch")
    store(out/"done.json", dict(errors=errors, files={n: sha(out/n) for n in
                                ("weights.pt", "risk.npz", "location.npz", "fit.json")}))


if __name__ == "__main__":
    with telemetry(Path(sys.argv[1])):
        main(*map(Path, sys.argv[1:]))

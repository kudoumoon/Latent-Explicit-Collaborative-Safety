"""Fixed terminal-epoch training and deployment without labels."""
from pathlib import Path
import random
import time

import numpy as np
import torch
from wms.safemove import require
from experiments.E4_67C11_value.intake import digest
from .model import Reader, objective, rank

SEED = 2401
EPOCHS = 24
FIELDS = ("h", "index", "geo", "segment", "moves", "mask")


def settings(device):
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(3)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if device == "cuda":
        require(torch.cuda.device_count() == 1, "one device")
        total = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(4800*2**20/total)
        print("GPU", torch.cuda.get_device_name(0), torch.cuda.mem_get_info(), flush=True)


def validate(d):
    h, index, geo, segment, moves, mask = (d[k] for k in FIELDS)
    require(h.ndim == 4 and h.shape[0] == len(index) and
            index.ndim == 3 and index.shape == mask.shape == geo.shape[:-1]
            and mask.dtype == bool and index.dtype.kind == "i" and index.min() >= 0
            and index.max() < h.shape[1] and moves.shape == (*index.shape[:2], 2)
            and segment.shape == (*index.shape, 4) and (segment >= 0).all()
            and all(np.isfinite(t).all() for t in (h, geo, segment, moves)), "reader inputs")


def batch(d, rows, device):
    return {k: torch.as_tensor(np.ascontiguousarray(d[k][rows]), device=device,
                               dtype={"index": torch.long, "mask": torch.bool}.get(k, torch.float64))
            for k in FIELDS}


def statistics(d, rows):
    # One vote per unique, real training source. Never include padding.
    s = ss = 0.
    count = 0
    for i in rows:
        real = np.unique(d["index"][i][d["mask"][i]])
        x = d["h"][i, real].astype(float)
        s = s+x.sum(0)
        ss = ss+np.square(x).sum((0, 2))
        count += len(x)
    mu = s/count
    scale = np.sqrt((ss/count-np.square(mu).sum(1))/mu.shape[-1])
    require(np.isfinite(scale).all() and (scale > 0).all(), "empty visual stream")
    return mu, scale[:, None]


def load(path, device="cpu"):
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    model = Reader(**ckpt["config"]).double()
    model.load_state_dict(ckpt["model"])
    return model.to(device).eval()


def fit(path, d, y, proof, groups, mode, device, batch_groups, share=False):
    """groups indexes rows in d and training targets. Each row appears exactly once."""
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    rows = groups.ravel()
    require(len(np.unique(rows)) == len(rows) and np.isin(y[rows], [-1, 0, 1]).all()
            and proof.dtype == bool and proof[rows].shape == d["mask"][rows].shape
            and not (proof[rows] & ~d["mask"][rows]).any(), "training labels")
    cfg = dict(streams=d["h"].shape[-2], channels=d["h"].shape[-1],
               geometry=d["geo"].shape[-1], mode=mode, share=share)
    model = Reader(**cfg).double().to(device)
    mu, scale = statistics(d, rows)
    model.centre.copy_(torch.from_numpy(mu))
    model.scale.copy_(torch.from_numpy(scale))
    opt = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.01)
    trace = []
    start = time.monotonic()
    for epoch in range(EPOCHS):
        order = rng.permutation(groups)
        losses = []
        for offset in range(0, len(order), batch_groups):
            j = order[offset:offset+batch_groups].ravel()
            b = batch(d, j, device)
            labels = torch.as_tensor(y[j], dtype=torch.float64, device=device)
            truth = torch.as_tensor(proof[j], device=device)
            opt.zero_grad(set_to_none=True)
            loss, vals = objective(model, b, labels, truth, groups.shape[1], epoch)
            loss.backward()
            nnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), 2., error_if_nonfinite=True)
            opt.step()
            losses.append(torch.cat((loss.detach()[None], vals, nnorm[None])))
        row = torch.stack(losses).mean(0).cpu().tolist()
        require(np.isfinite(row).all(), "nonfinite objective")
        trace.append(row)
        if epoch in (0, 5, 11, 17, 23):
            print(path.name, "epoch", epoch+1, row, time.monotonic()-start, flush=True)
    with path.open("xb") as f:
        torch.save(dict(config=cfg, model=model.state_dict(), epochs=EPOCHS, seed=SEED), f)
    deployed = load(path, device)
    for k, v in model.state_dict().items():
        require(torch.equal(v, deployed.state_dict()[k]) and torch.isfinite(v).all().item(),
                "checkpoint mismatch")
    return deployed, dict(weights=digest(path), losses=trace, seconds=time.monotonic()-start,
                          parameters=sum(p.numel() for p in model.parameters()))


@torch.no_grad()
def infer(model, d, rows, k, device, chunk=6, roll=False):
    items = []
    for i in range(0, len(rows), chunk):
        b = batch(d, rows[i:i+chunk], device)
        if roll:
            # Permute source assignments among legal sites, never substitute a padded address.
            idx = b["index"].cpu().numpy().copy()
            for addr, valid in zip(idx.reshape(-1, idx.shape[-1]),
                                   b["mask"].cpu().numpy().reshape(-1, idx.shape[-1])):
                addr[valid] = np.roll(addr[valid], 1)
            b["index"] = torch.from_numpy(idx).to(device)
        r, w, state = model(**b)
        order = rank(model, w, state, b["mask"], k)
        static = rank(model, w, state, b["mask"], k, adaptive=False)
        require(torch.isfinite(w).all().item() and torch.isfinite(r).all().item(), "scores")
        reverse = {name: t if name == "h" else t.flip(1) for name, t in b.items()}
        rr, ww, ss = model(**reverse)
        torch.testing.assert_close(rr.flip(1), r, rtol=1e-10, atol=1e-11)
        torch.testing.assert_close(ww.flip(1), w, rtol=1e-10, atol=1e-11)
        require(torch.equal(rank(model, ww, ss, reverse["mask"], k).flip(1), order), "order drift")
        items.append(tuple(t.cpu().numpy() for t in (r, w, order, static)))
    return tuple(np.concatenate(v) for v in zip(*items, strict=True))


def memory(device):
    if device == "cuda":
        return dict(peak_allocated=torch.cuda.max_memory_allocated(),
                    peak_reserved=torch.cuda.max_memory_reserved())
    return {}

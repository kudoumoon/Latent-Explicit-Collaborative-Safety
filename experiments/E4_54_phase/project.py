"""Blind phase moments and queries. Test images cannot update a trained decoder."""
from pathlib import Path
import csv
import json
import os
import sys
import time

import numpy as np
import torch

from experiments.E4_52_history_binding.protocol import check, sha, store
from experiments.E4_53_segment import audit
from experiments.E4_53_segment.capture import clock_row, telemetry
from experiments.E4_53_segment.features import TOKENS, actions, grid, local, masks, times
from experiments.E4_53_segment.pack import UE_DIGEST, key, items
from .inputs import original, sealed

CHANNELS = {"b33": 2048, "vae": 32}


def train_sets(panel, uids):
    """Only training membership, never penetration labels."""
    if panel == "fresh":
        return {}
    if panel == "main":
        return {"train": set(uids)}
    root = Path(os.environ["UE"])
    check(panel == "ue" and sha(root/"SHA256SUMS") == UE_DIGEST, "UE split manifest")
    pins = dict(tuple(s.split("  ", 1))[::-1] for s in (root/"SHA256SUMS").read_text().splitlines())
    for name in ("manifest.csv", "folds.json"):
        check(sha(root/name) == pins[name], "UE split changed")
    with (root/"manifest.csv").open(encoding="utf-8-sig", newline="") as stream:
        a = {v["clip"] for v in csv.DictReader(stream) if v["family"] == "A"}
    split = audit.read(root/"folds.json")
    groups = {f: {key("ue", clip) for clip in a.intersection(r["train"])} for f, r in split.items()}
    check(len(groups) == 4 and all(len(v) == 24 and v <= uids for v in groups.values()),
          "UE training coverage")
    return groups


def targets(rgb):
    """Observed training colors, expressed relative to each frame's spatial mean."""
    color = rgb.reshape(13, 30, 16, 52, 16, 3).mean((2, 4)).reshape(13, TOKENS, 3)/255.
    y = color - color.mean(1, keepdims=True)
    return color, y[1:].reshape(3, 4, TOKENS, 3).transpose(0, 2, 1, 3).reshape(3*TOKENS, 12)


def phase_pools(full, weights):
    """Read each per-frame query on the native H once. Keep time and stripe axes."""
    _, p, s, b, n = weights.shape
    x = full.reshape(4, n, -1)
    x = x - x.mean(1, keepdim=True)
    w = torch.as_tensor(weights, dtype=x.dtype, device=x.device)
    head = w[0].reshape(-1, n) @ x[0]
    group = w[1:].reshape(3, 4*p*s*b, n) @ x[1:]
    value = group.reshape(3, 4, p, s, b, -1).permute(2, 3, 0, 4, 1, 5)
    first = head.reshape(p, s, 1, b, -1)
    base = torch.cat((first, value.mean(-2)), dim=2).flatten(2)
    return base, value, x[1:].reshape(3*n, -1)


def solve(xtx, xty):
    ridge = .01 * float(xtx.trace()) / len(xtx)
    check(np.isfinite(ridge) and ridge > 0, "nonpositive regularizer")
    design = xtx + ridge * torch.eye(len(xtx), dtype=xtx.dtype, device=xtx.device)
    coef = torch.linalg.solve(design, xty)
    error = float((design @ coef - xty).norm() / xty.norm())
    check(torch.isfinite(coef).all().item() and error < 1e-9, "ridge solve failed")
    return coef.cpu().numpy(), ridge, error


def save(path, content):
    check(all(np.isfinite(v).all() for v in content.values()), "nonfinite statistic")
    with path.open("xb") as f:
        np.savez(f, **content)
    return sha(path)


def camera_only(x, panel):
    act = actions(x, panel)
    w, support = masks(x["pose"], x["camera"], act)
    return act, w, support


def controls(rgb, w, scores, panel):
    color, teaching = targets(rgb)
    official = np.array([v["p"] for v in scores])
    passes = official[:, 0].reshape(-1, 2) if panel == "ue" else official[:, [3, 2, 0]]
    return dict(p=passes, current=grid(color[-1:]), rgb=local(times(w), times(color)),
                rgb_exact=local(w, color, exact=True)), teaching


@torch.no_grad()
def project(out, panel, input_root, capture, capture_pin, input_pin, warnings):
    check(panel in ("main", "ue", "fresh"), "panel")
    device = torch.device("cuda")
    torch.manual_seed(454)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    free, total = torch.cuda.mem_get_info()
    check(torch.cuda.device_count() == 1 and free >= int(os.environ["START_MIB"])*2**20,
          "CUDA assignment or headroom")
    torch.cuda.set_per_process_memory_fraction(int(os.environ["CAP_MIB"])*2**20/total)
    check(sha(capture/"capture.json") == capture_pin, "changed capture manifest")
    if panel != "fresh":
        sealed(input_root, panel)
        original(capture, "s53b"+panel)
    pack = input_root/"pack"
    index, report = audit.accepted(pack, input_pin, capture)
    check(index["panel"] == panel and len(index["entries"]) == (64 if panel == "ue" else 216),
          "panel census")
    groups = train_sets(panel, set(index["entries"]))
    stats = {}
    for fold in groups:
        stats[fold] = {}
        for name, c in CHANNELS.items():
            stats[fold][name] = [torch.zeros(c, d, dtype=torch.float64, device=device)
                                 for d in (c, 12)]
    begin = time.monotonic()
    files, fits = {}, {}
    for uid, x in items(pack, input_pin):
        if warnings:
            raise warnings[0]
        rec, h, z = audit.decode(capture, uid, index, report, x)
        act, w, support = camera_only(x, panel)
        features = dict(action=act, support=support)
        control, teaching = controls(x["rgb"], w, rec["scores"], panel)
        check(act.shape[:2] == control["p"].shape, "control paths")
        members = [fold for fold, train in groups.items() if uid in train]
        if members:
            y = torch.as_tensor(teaching, dtype=torch.float64, device=device)
        for name, src in (("b33", h), ("vae", z.permute(1, 2, 3, 0))):
            base, bank, matrix = phase_pools(src.to(device=device, dtype=torch.float64), w)
            features[name] = base.cpu().numpy()
            features[name+"_bank"] = bank.cpu().numpy()
            if members:
                # Share a single per-history product across the training folds containing it.
                gram, rhs = matrix.T @ matrix, matrix.T @ y
                for fold in members:
                    xx, xy = stats[fold][name]
                    xx.add_(gram)
                    xy.add_(rhs)
                del gram, rhs
            del matrix, bank, base
        # Separate files make it possible to verify the primary readout without loading controls.
        files[uid] = [save(out/(uid+suffix), values) for suffix, values in
                      ((".npz", features), (".controls.npz", control))]
        print("projected", len(files), uid, json.dumps(clock_row(begin)), flush=True)
    for fold, train in groups.items():
        weights, diagnostics = {}, {}
        for name in CHANNELS:
            xx, xy = stats[fold][name]
            coef, ridge, error = solve(xx, xy)
            weights.update({name: coef, name+"_xx": xx.cpu().numpy(), name+"_xy": xy.cpu().numpy()})
            diagnostics[name] = dict(ridge=ridge, relative_error=error)
        fits[fold] = dict(sha=save(out/(fold+".decoder.npz"), weights), training=sorted(train),
                          token_rows=len(train)*3*TOKENS, diagnostics=diagnostics)
    check(files.keys() == index["entries"].keys(), "incomplete panel")
    if warnings:
        raise warnings[0]
    store(out/"project.json", dict(panel=panel, inputs=input_pin, capture=capture_pin,
                                   files=files, fits=fits, **clock_row(begin)))


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    with telemetry(folder) as failures:
        project(folder, sys.argv[2], Path(sys.argv[3]), Path(sys.argv[4]),
                sys.argv[5], sys.argv[6], failures)

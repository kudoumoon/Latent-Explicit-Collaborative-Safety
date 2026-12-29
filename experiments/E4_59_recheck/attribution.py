"""Post hoc WP attribution, separated from the original selection and geometry."""
from pathlib import Path
import sys
import os
import json
import csv
import time

import numpy as np
import torch

from experiments.E4_52_history_binding.protocol import sha, check, store
from experiments.E4_53_segment.capture import telemetry
from .train import PIN, head, learn, load, choose, select_inputs, write
from .physical import EPS, verify

FIRST = "e6d50c3cc019fc084d9a8362db7161d258b7d031f331d44ff0f57cf1c759ad54"
MODELS = ("WM", "WS", "WR", "native", "diff", "plus", "minus")
FIXED = ("WP", "swapWP", "rollWP", "xxWP")


def features(x, m, xx):
    which = dict(WM="GM", WS="GS", WR="GR", swapWP="swap", rollWP="roll",
                 plus="GS", minus="GS")
    check(m in MODELS+FIXED, "bad model")
    a = select_inputs(x, which.get(m, "WP"))
    a[:, :, 1:9] = 0.
    if m == "xxWP":
        a[:, :, 9:] = a[xx, :, 9:]
    elif m == "diff":
        a[:, :, 9:11] = 0.
    elif m in ("native", "plus", "minus"):
        if m == "minus":
            a[:, :, 9:11] = a[:, :, 11:]
        a[:, :, 11:] = 0.
    return a


def main(out, base, first):
    check((base/"exit").read_text().strip() == (first/"exit").read_text().strip() == "0"
          and sha(base/"prepared.json") == PIN and sha(first/"done.json") == FIRST, "archive")
    for k, v in json.loads((first/"done.json").read_text())["files"].items():
        check(sha(first/k) == v, "original drift")
    torch.cuda.set_per_process_memory_fraction(
        int(os.environ["CAP_MIB"])*2**20/torch.cuda.get_device_properties(0).total_memory)
    torch.use_deterministic_algorithms(True)
    index, rows, x = load(base)
    with (first/"selected.csv").open() as f:
        ref = list(csv.DictReader(f))
    weights = torch.load(first/"weights.pt", map_location="cpu", weights_only=True)
    points = []
    for item in index:
        with np.load(base/item["uid"]/"supervision.npz", allow_pickle=False) as f:
            points.append(f["gaps"] < -EPS)
    points = np.concatenate(points)
    y = np.array([r["block"] for r in rows])
    folds = np.array([r["fold"] for r in rows])
    xx = np.array([n//54*54+48+n%6 for n in range(len(rows))])
    for j, n in enumerate(xx):
        check(rows[n]["state"] == "XX" and all(rows[n][k] == rows[j][k]
              for k in ("layout", "panel", "path", "end_m", "fold")), "xx identity")
    saved, fits = {}, []
    for m in FIXED+MODELS:
        data = torch.from_numpy(features(x, m, xx)).cuda()
        for fold in range(6):
            tr, te = np.flatnonzero(folds != fold), np.flatnonzero(folds == fold)
            params = weights[f"WP{fold}"]
            check(np.array_equal(tr, params["train"].numpy()), "fold mismatch")
            if m in FIXED:
                net = head(fold)
                net.load_state_dict(params["model"])
                net = net.eval().cuda()
                mu, scale = params["mu"].cuda(), params["scale"].cuda()
            else:
                start = time.monotonic()
                net, mu, scale, losses = learn(data, y, points, fold, tr)
                saved[m+str(fold)] = dict(model={k: v.cpu() for k, v in net.state_dict().items()},
                                          mu=mu.cpu(), scale=scale.cpu(), train=torch.from_numpy(tr))
                fits.append(dict(name=m, fold=fold, losses=losses, seconds=time.monotonic()-start))
            z, ids = choose(data[te], net, mu, scale)
            for j, val, tile in zip(te, z, ids, strict=True):
                if m == "WP" or (m == "xxWP" and rows[j]["state"] == "XX"):
                    check(ref[j]["uid"] == rows[j]["uid"] and int(ref[j]["WP_tile"]) == tile
                          and abs(float(ref[j]["WP_z"])-val) < 1e-10, "WP reconstruction")
                rows[j][m+"_z"] = float(val)
                rows[j][m+"_tile"] = int(tile)
        print(m, len(fits), torch.cuda.max_memory_allocated(), flush=True)
    check(len(fits) == 42, "missing fit")
    store(out/"fits.json", fits)
    with (out/"weights.pt").open("xb") as f:
        torch.save(saved, f)
    write(out/"selected.csv", rows)
    for n, item in enumerate(index):
        folder = base/item["uid"]
        with np.load(folder/"sensor.npz", allow_pickle=False) as f:
            depth, poses, paths = f["depth"], f["poses"], f["paths"]
        with np.load(folder/"supervision.npz", allow_pickle=False) as f:
            gaps = f["gaps"]
        for j in range(6):
            r = rows[6*n+j]
            for m in FIXED+MODELS:
                k = r[m+"_tile"]
                g = verify(depth, poses, paths[j], k)
                check(abs(g-gaps[j, k]) < 1e-10, "recheck")
                r[m+"_gap"] = g
    write(out/"cases.csv", rows)
    store(out/"done.json", dict(parent=FIRST, pin=PIN, peak=torch.cuda.max_memory_allocated(),
                                reserved=torch.cuda.max_memory_reserved(), files={f: sha(out/f)
                                for f in ("fits.json", "weights.pt", "cases.csv", "selected.csv")}))


if __name__ == "__main__":
    with telemetry(Path(sys.argv[1])):
        main(*map(Path, sys.argv[1:]))

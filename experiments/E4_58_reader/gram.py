"""Construct direct message contrasts without using E4.57 risk scores or gradients."""
import csv
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch

from experiments.E4_52_history_binding.protocol import check, sha, store
from experiments.E4_53_segment.capture import telemetry
from experiments.E4_53_segment.pack import key
from experiments.E4_53_segment.scene import STATES

LAYOUTS = range(455101, 455125)
PANELS = ("warp", "uniform")
LEDGER = "c0292289c8fa82d9c57f032163ad43ea5be8febfef3741a612376bf813cb5ab7"
DIM = 24576


def source(tag):
    file = Path("docs/goal/E4_57/runs.csv")
    check(sha(file) == LEDGER, "archive index")
    with file.open(newline="") as stream:
        row, = [r for r in csv.DictReader(stream) if r["task"] == tag]
    root = Path("outputs/E4_57_pair")/row["run"]
    meta = root/row["evidence"]
    check(sha(meta) == row["sha256"] and (root/"exit").read_text().strip() == "0"
          and (root/"commit").read_text().strip() == row["commit"], "archive "+tag)
    return root, json.loads(meta.read_text())


def pair_features(d):
    check(d.shape == (2, 6, DIM) and np.isfinite(d).all(), "invalid pair")
    return -.5*(d[0]+d[1]), .5*(d[0]-d[1])


def sequence():
    for layout in LAYOUTS:
        for panel in PANELS:
            for state in STATES:
                yield panel, layout, state, key("e455/"+panel, f"{layout}-{state}")


def main(out):
    torch.manual_seed(458)
    root, meta = source("s57prep")
    check(sha(root/"fields.npz") == meta["sha"], "hidden feature hash")
    with np.load(root/"fields.npz", allow_pickle=False) as data:
        ids = data["ids"].tolist()
        hidden = data["test0"].reshape(432, 6, DIM)
    seq = list(sequence())
    check(len(set(ids)) == len(seq) == 432 and set(ids) == {k[-1] for k in seq}, "history census")
    p, q = np.empty_like(hidden), np.empty_like(hidden)
    w = np.empty((432, 6, 6240), dtype=np.float64)
    for group in PANELS:
        folder, receipt = source("s57"+group)
        check(receipt["panel"] == group and set(receipt["files"]) ==
              {k[-1] for k in seq if k[0] == group}, "source list")
        for n, (panel, _, _, uid) in enumerate(seq):
            if group != panel:
                continue
            path = folder/(uid+".npz")
            check(sha(path) == receipt["files"][uid], "changed map "+uid)
            with np.load(path, allow_pickle=False) as z:
                p[n], q[n] = pair_features(z["delta"][:, :, :DIM])
                w[n] = z["window"]
        print("verified", group, flush=True)
    b = hidden[[ids.index(row[-1]) for row in seq]]
    for x in (w, b, p, q):
        check(np.isfinite(x).all() and x.dtype == np.float64, "native fp64")
    grouped = w.reshape(24, 2, 9, 6, -1)
    check(np.all(grouped == grouped[:, :, :1]), "geometry varies with object state")
    torch.cuda.set_per_process_memory_fraction(
        int(os.environ["CAP_MIB"])*2**20/torch.cuda.get_device_properties(0).total_memory)
    arrays, errors = {}, {}
    for name, x in zip(("P", "Q", "W", "B"), (p, q, w, b), strict=True):
        x = np.ascontiguousarray(x.reshape(2592, -1))
        device = torch.from_numpy(x).cuda()
        gram = (device @ device.T).cpu().numpy()
        del device
        ix = np.arange(0, len(x), 83)
        ref = x[ix] @ x[ix].T
        errors[name] = float(np.max(abs(gram[np.ix_(ix, ix)]-ref))/(1+abs(ref).max()))
        check(errors[name] < 1e-10 and np.isfinite(gram).all(), "CPU/GPU dot product")
        arrays[name] = (gram+gram.T)*.5
        print("computed", name, errors[name], torch.cuda.max_memory_allocated(), flush=True)
    file = out/"raw.npz"
    with file.open("xb") as stream:
        np.savez(stream, **arrays)
    store(out/"gram.json", dict(ledger=LEDGER, sha=sha(file), errors=errors, seed=458,
                               peak=torch.cuda.max_memory_allocated(),
                               reserved=torch.cuda.max_memory_reserved()))


if __name__ == "__main__":
    output = Path(sys.argv[1])
    with telemetry(output), torch.no_grad():
        main(output)

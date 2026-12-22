"""Read individual archived histories. No object masks, state labels or future actions."""
import csv
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

from experiments.E4_52_history_binding.protocol import check, sha, store
from experiments.E4_53_segment.audit import read
from experiments.E4_53_segment.capture import telemetry
from experiments.E4_53_segment.features import times
from experiments.E4_54_phase.project import save
from experiments.E4_56_flow.attribute import capture
from experiments.E4_56_flow.manifest import histories, PANELS
from experiments.E4_56_flow.messages import pooled, pullback
from experiments.E4_56_flow.pool import N, S, D, Windows
from experiments.E4_56_flow.source_audit import fetch

LEDGER = "f21c95d74f5ddddb5b15b349d5ff758f45f83dfb7a4543d2ea69ff2c49cae044"
SHIFTS = (0, 4, -4)


def rotate(v, shift):
    return v.unflatten(-2, (4, 30, 52)).roll(shift, -2).flatten(-4, -2)


def lift(data, windows, matrix, weight, gate):
    blocks = []
    for t, item in enumerate(data.split([len(w) for w in windows.rows], dim=1)):
        if matrix is not None:
            item = (item.unflatten(-1, (-1, 4)) @ matrix[t].T).flatten(-2)
        blocks.append((item @ weight.T)*gate[t])
    return windows.summarize(blocks)


def branch(row, weight, windows, g):
    device = g.device
    gate = row["gate"].to(g)
    matrix = None if row["matrix"] is None else row["matrix"].to(g)
    adjoint = pullback(g[None, :, None], windows.decoder, matrix, gate, weight, 16)
    result = g.new_zeros((3, 6, N))
    att = g.new_zeros((6, N))
    norm = g.new_zeros(N)
    vectors = []
    for h in range(0, 16, 2):
        sl = slice(h, h+2)
        a, p, v, _ = pooled(row, sl, windows.rows, device)
        check(v.shape == (2, N, 128), "head dimensions")
        norm += v.square().sum((0, 2))
        relative = a - a.sum(2, keepdim=True)*p[:, None]
        chunks = relative.split([len(w) for w in windows.rows], dim=1)
        # D is projected with the frozen spatial windows. Remove each same-slot block.
        coeff = g.new_zeros((2, 6, N, 128))
        for t, (d, b) in enumerate(zip(chunks, adjoint, strict=True)):
            d[:, :, t*S:(t+1)*S] = 0
            d = d.reshape(2, -1, 6, 3, N).permute(0, 2, 4, 1, 3).flatten(-2)
            att += d.abs().sum((0, 3))
            # b: edge, query, quadrature, field, phase, band, head, dim
            back = b[0, :, 0, :, :, :, sl, :].sum(1).permute(3, 0, 1, 2, 4).flatten(2, 3)
            coeff += d @ back
        parts = []
        for j, shift in enumerate(SHIFTS):
            moved = rotate(v, shift)
            result[j] += torch.einsum("hqnd,hnd->qn", coeff, moved)
            parts.append(relative @ moved)
        vectors.append(torch.stack(parts).transpose(1, 2))
    data = torch.cat(vectors, dim=2).flatten(-2)
    feat = lift(data, windows, matrix, weight, gate)
    err = (result.sum(-1)-(feat*g).sum(-1)).abs().max().item()
    check(err < 1.e-7, "source/feature derivative closure")
    return result, att, norm, feat, err


def extract(raw, w, dec, maps, grad):
    windows = Windows(w, dec)
    group = [branch(raw[name], maps[name]["weight"].to(grad), windows, grad)
             for name in ("33.reg", "33.cam")]
    score, att, norm, feat = [group[0][i]+group[1][i] for i in range(4)]
    proj = times(w).sum(3).reshape(4, 6, S).transpose(1, 0, 2).reshape(6, N)
    return dict(score=score.cpu().numpy(), attention=att.cpu().numpy(),
                value=norm.sqrt().cpu().numpy(), window=proj,
                delta=(feat[1:]-feat[0]).cpu().numpy(),
                error=np.array([x[4] for x in group]))


def load_source(panel, jobs):
    ledger = Path("docs/goal/E4_56/runs.csv")
    check(sha(ledger) == LEDGER and panel in PANELS, "parent version")
    with ledger.open(newline="") as stream:
        row, = [r for r in csv.DictReader(stream) if r["tag"] == "s56"+panel]
    source = Path("outputs/E4_56_flow")/row["run"]
    meta = capture(source, row["sha256"], panel, jobs)
    pack, _, _, idx, _, _, _ = histories(jobs, panel)
    maps = torch.load(source/"maps.pt", map_location="cpu", weights_only=True)
    return source, meta, pack, idx, maps


def main(out, panel, jobs, prep, pin):
    check(sha(prep/"ready.json") == pin and (prep/"exit").read_text().strip() == "0",
          "prepare run")
    check(sha(prep/"fields.npz") == read(prep/"ready.json")["sha"], "fields")
    with np.load(prep/"fields.npz", allow_pickle=False) as z:
        ids = list(z["ids"])
        grad = np.hstack((z["g0"], z["g1"])).reshape(432, 6, -1)
        decoder = z["decoder"]
    source, meta, pack, idx, maps = load_source(panel, jobs)
    check(len(meta["entries"]) == 216 and len(set(ids)) == 432, "panel census")
    torch.cuda.set_per_process_memory_fraction(
        int(os.environ["CAP_MIB"])*2**20/torch.cuda.get_device_properties(0).total_memory)
    torch.manual_seed(457)
    dec = torch.from_numpy(decoder).cuda().double()
    files = {}
    for uid in sorted(meta["entries"]):
        start = time.monotonic()
        raw, desc = fetch(source, meta, uid, pack, idx)
        values = extract(raw, desc[4], dec, maps, torch.from_numpy(grad[ids.index(uid)]).cuda())
        files[uid] = save(out/(uid+".npz"), values)
        del raw, desc
        print(len(files), uid, time.monotonic()-start, float(values["error"].max()),
              torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved(), flush=True)
    store(out/"sources.json", dict(panel=panel, files=files, pin=pin,
                                   parent=sha(source/"flow.json"), seed=457))


if __name__ == "__main__":
    output = Path(sys.argv[1])
    with telemetry(output), torch.no_grad():
        main(output, sys.argv[2], Path(sys.argv[3]), Path(sys.argv[4]), sys.argv[5])

"""Secondary, read-only component verification on sealed QKV.

The pilot reconstructs the original single observation. It never evaluates a label,
a direction or a sender ranking. The full mode reuses E4.56 pairs and gradients.
"""
import os
import sys
from pathlib import Path
import time

import numpy as np
import torch

from experiments.E4_52_history_binding.protocol import check, sha, store
from experiments.E4_53_segment.audit import read
from experiments.E4_53_segment.pack import validate
from experiments.E4_54_phase.project import camera_only, save
from experiments.E4_55_evidence.inputs import LAYOUTS
from .attribute import capture, load_gradients, GROUPS
from .gradients import labels
from .manifest import histories, PILOT, decoder, NAMES
from .messages import TAGS, pooled, products, changes, pullback, contract
from .pool import D, S, N, Windows

PILOT_SHA = "32d29ca40f7b9097efcdfcd42859832a058d8fc3b0d803e2527661221a84b7cc"
HEADS = 16
CHUNK = 2
CPU = torch.device("cpu")


def fetch(source, receipt, uid, pack, index):
    f = source/(uid+".json")
    check(sha(f) == receipt["entries"][uid], "sample receipt")
    record = read(f)
    path = source/(uid+".pt")
    check(sha(path) == record["raw"], "QKV hash")
    raw = torch.load(path, map_location="cpu", weights_only=True)
    check(set(raw) == set(GROUPS), "layer identity")
    f = pack/(uid+".npz")
    check(sha(f) == index["entries"][uid], "input hash")
    with np.load(f, allow_pickle=False) as file:
        data = dict(file)
    validate(data)
    act, weights, _ = camera_only(data, "fresh")
    return raw, (data["pose"], data["camera"], data["commands"], act, weights,
                 data["rgb"][0].copy())


def check_layout(items):
    ref, descriptor = items[0]
    for raw, d in items:
        check(all(np.array_equal(x, y) for x, y in zip(d, descriptor, strict=True)), "moving window")
        for label, row in raw.items():
            for k in ("matrix", "gate"):
                check((row[k] is None and ref[label][k] is None) or
                      torch.equal(row[k], ref[label][k]), "context-dependent transform")
            check(row["q"].shape == (HEADS, N, D//HEADS) and row["q"].dtype == torch.bfloat16
                  and row["gate"].shape == (4, D), "raw shape")
            for k in ("k", "v"):
                check(row[k].shape[1] > N and
                      torch.equal(row[k][:, :-N], ref[label][k][:, :-N]), "conditions differ")
    return [x for x, _ in items], descriptor[4]


def pilot(out, source, jobs, dec):
    pack, _, _, idx, _, _, _ = histories(jobs, "warp")
    check((source/"exit").read_text().strip() == "0" and sha(source/"flow.json") == PILOT_SHA,
          "pilot receipt")
    meta = read(source/"flow.json")
    check(list(meta["entries"]) == [PILOT] and sha(source/"maps.pt") == meta["maps"],
          "pilot provenance")
    maps = torch.load(source/"maps.pt", map_location="cpu", weights_only=True)
    raw, w = check_layout([fetch(source, meta, PILOT, pack, idx)])
    parts = source/(PILOT+".npz")
    check(sha(parts) == read(source/(PILOT+".json"))["file"], "pilot parts")
    with np.load(parts, allow_pickle=False) as f:
        measured = f["parts"]
    windows = Windows(w, dec)
    g = torch.randn(1, 6, 2, 24603, generator=torch.Generator().manual_seed(456), dtype=torch.float64)
    # Numerical adjoint test, not a fitted or an observed direction.
    t0 = time.monotonic()
    errors = []
    for name in GROUPS:
        row = raw[0][name]
        matrix = row["matrix"].double() if row["matrix"] is not None else None
        grad = pullback(g, dec, matrix, row["gate"].double(), maps[name]["weight"].double(), HEADS)
        summed = 0.
        for start in range(0, HEADS, CHUNK):
            sl = slice(start, start+CHUNK)
            z = pooled(row, sl, windows.rows, CPU)
            y = products(z, z)
            cond = torch.zeros_like(y[:1])
            cond[0, 0] = z[3]
            messages = torch.cat((y, cond), dim=0)
            traces = contract(messages, grad, 0, sl)
            summed = summed + traces.sum((1, 2, 5))
        for field, prefix in enumerate(("d", "m", "cond")):
            for slot in range(4 if field < 2 else 1):
                k = prefix+str(slot) if field < 2 else prefix
                p = torch.from_numpy(measured[NAMES.index(name+"."+k)])
                ref = (p[:, None, :]*g[0]).sum(-1)
                errors.append(float((ref-summed[:, slot, field]).abs().max()))
        print("unit", len(errors), time.monotonic()-t0, flush=True)
    check(max(errors) < 1e-7, "adjoint integrity")
    store(out/"pilot.json", dict(time=time.monotonic()-t0, checks=len(errors), maximum=max(errors),
                                 uid=PILOT, seed=456, source=PILOT_SHA))


def align(table, loc, keys, panel, layout):
    indices = {loc[uid]: j for j, uid in enumerate(keys)}
    lookup = {}
    for i, row in enumerate(table):
        if row["panel"] != panel or row["layout"] != layout:
            continue
        pair = indices[row["left"]//6], indices[row["right"]//6]
        check(row["left"] % 6 == row["right"] % 6, "query mismatch")
        lookup.setdefault(pair, {})[row["left"] % 6] = i
    check(len(lookup) == 12 and all(set(d) == set(range(6)) for d in lookup.values()),
          "layout edge coverage")
    return list(lookup), np.array([[d[k] for k in range(6)] for d in lookup.values()])


def full_layout(records, weights, dec, maps, edges, idx, gradients):
    windows = Windows(weights, dec)
    gradient = torch.stack([torch.cat([torch.from_numpy(gradients[k+suffix][idx])
                                      for k in ("base", "offset")], dim=-1)
                            for suffix in ("", "_error")], dim=2)
    result = np.empty((12, 6, 4, HEADS, 4, 4, len(TAGS), 2))
    difference = 0.
    for gnum, group in enumerate(GROUPS):
        rows = [sample[group] for sample in records]
        row = rows[0]
        matrix = row["matrix"].double() if row["matrix"] is not None else None
        grad = pullback(gradient, dec, matrix, row["gate"].double(),
                        maps[group]["weight"].double(), HEADS)
        for start in range(0, HEADS, CHUNK):
            sl = slice(start, start+CHUNK)
            q = [pooled(r, sl, windows.rows, CPU) for r in rows]
            self_message = [products(z, z) for z in q]
            for j, (i0, i1) in enumerate(edges):
                terms = changes(q[i0], q[i1], self_message[i0], self_message[i1])
                val = contract(terms, grad, j, sl)
                check(bool(torch.isfinite(val).all()), "invalid projected term")
                result[j, :, gnum, sl] = val[..., 0].numpy()
                difference = max(difference, float(val[..., 1].abs().max()))
            del q, self_message
    check(difference < 1e-7, "quadrature resolution")
    return result.reshape((72,)+result.shape[2:]), difference


def full(out, source, jobs, dec, pin, panel, frozen):
    receipt = capture(source, pin, panel, jobs)
    maps = torch.load(source/"maps.pt", map_location="cpu", weights_only=True)
    pack, _, _, index, _, _, _ = histories(jobs, panel)
    table, ids, _, grads = load_gradients(frozen)
    loc = {uid: i for i, uid in enumerate(ids)}
    by_state = labels(jobs)
    manifest = {}
    t0 = time.monotonic()
    for layout in LAYOUTS:
        keys = [u for (p, ll, _), u in by_state.items() if p == panel and ll == layout]
        check(len(keys) == 9, "history coverage")
        edges, idx = align(table, loc, keys, panel, layout)
        raw, w = check_layout([fetch(source, receipt, uid, pack, index) for uid in keys])
        values, err = full_layout(raw, w, dec, maps, edges, idx, grads)
        file = out/f"{layout}.npz"
        manifest[file.name] = save(file, dict(keys=idx.ravel(), values=values,
                                               order_error=np.array(err)))
        print("processed", layout, err, round(time.monotonic()-t0, 1), flush=True)
        del raw, values
    store(out/"sources.json", dict(panel=panel, files=manifest, source=pin,
                                    tags=TAGS, chunk=CHUNK, seconds=time.monotonic()-t0))


@torch.no_grad()
def main(out, mode, source, jobs, older, extra):
    torch.set_num_threads(6)
    dec = torch.from_numpy(decoder(older))
    check(os.environ["CUDA_VISIBLE_DEVICES"] == "", "CPU job only")
    if mode == "pilot":
        check(not extra, "pilot arguments")
        pilot(out, source, jobs, dec)
    else:
        check(mode == "full" and len(extra) == 3, "source arguments")
        full(out, source, jobs, dec, extra[0], extra[1], Path(extra[2]))


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2], *map(Path, sys.argv[3:6]), sys.argv[6:])

"""E4.50 second VAE process. Reference pixels can only enter after natural sealing."""
import json
import os
import sys
import time

import numpy as np
import torch

from experiments.E4_15_revisit import run as old
from experiments.E4_29_increment.run import bits, check, digest, ledgers, table, write
from experiments.E4_30_decode.run import encode
from experiments.E4_44_codec_null.common import sensor
from scripts.write_jobs import key, original, stage, upstream
from .integrity import binding
from .display import OUT, prepare, render
from .protocol import DESIGN, admit, selection


def verified(index, pilot):
    natural, _ = selection(index, pilot)
    raw = (OUT/"natural.json").read_bytes()
    first = json.loads(raw)
    events = list(map(json.loads, (OUT/"events.jsonl").read_bytes().splitlines()))
    pid = first["pid"]
    check(pid != os.getpid() and events[-1] == dict(stage="natural_sealed", pid=pid,
          sha256=digest(raw)) and first["shard"] == index and first["engineering"] is pilot
          and first["design"] == DESIGN and first["rows"] == stage(events, "video") and
          [key(row) for row in first["rows"]] == natural and
          first["inputs"] == json.loads(os.environ["E450_INPUTS"]), "natural seal required")
    binding(first, json.loads(os.environ["E450_INPUTS"]), upstream(pilot, verify_files=False), OUT)
    return first, digest(raw)


@torch.no_grad()
def controls(index, pilot):
    admit("display_probe" if pilot else "display")
    first, pin = verified(index, pilot)
    old.log(stage="calibration_start", sha256=pin, pid=os.getpid())
    vae = prepare(pilot)
    ledger, _ = ledgers()
    past = table(ledger, "encode", "seed world")
    targets = table(ledger, "target", "seed side bit")
    refs = original(True)
    _, requests = selection(index, pilot)
    rows = first["rows"].copy()
    for k in requests:
        s, w, side, _, _ = k
        bit = bits(w, side)
        h = sensor(old.PANEL/"past"/f"{s}_{w}.npz", 13, past[s, w])
        f = sensor(old.PANEL/"future"/f"{s}_{side}_{bit}.npz", 17, targets[s, side, bit])
        check(np.array_equal(h[-1], f[0]) and np.array_equal(f[-1], f[0]), "reference seam")
        z = encode(vae, np.concatenate((h, f[1:], f[1:]), axis=0))
        rows.append(render(vae, k, z, refs[k[:4]]))
    check(digest((OUT/"natural.json").read_bytes()) == pin, "changed natural predictions")
    write(OUT, "videos.jsonl", rows)
    seal = dict(shard=index, engineering=pilot, design=DESIGN, natural=pin, rows=len(rows),
                videos=digest((OUT/"videos.jsonl").read_bytes()),
                events_before_end=digest((OUT/"events.jsonl").read_bytes()),
                seconds=time.monotonic()-first["started"],
                allocated=max(first["allocated"], torch.cuda.max_memory_allocated()),
                reserved=max(first["reserved"], torch.cuda.max_memory_reserved()))
    write(OUT, "seal.json", seal)
    old.log(stage="end", **seal)


if __name__ == "__main__":
    from .formal import worker_args
    controls(*worker_args(sys.argv[1:], "display"))

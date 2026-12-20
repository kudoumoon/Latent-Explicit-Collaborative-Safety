"""Sensor-side construction. This process does not open any generated/future RGB."""
from itertools import product
import json
import os
from pathlib import Path
import resource
import shutil
import time

import numpy as np

from experiments.E4_29_increment.run import (LEDGERS, SEEDS, SIDES, WORLDS, check, digest,
                                              table, write)
from experiments.E4_44_codec_null.common import pinned, sensor
from .sensor import project

ROOT = Path(__file__).resolve().parents[2]
DESIGN = "1b22f4c1d86518d0ec737a7a17f92159984fac6b65c27c02b61f6b308f493294"
HISTORY_PIN = "ea701429b2001dc1842b1cc8c94d623fa08b9efe462252c05800a3c6c4598167"
PINS = {"experiments/E4_49_sensor_challenge/design.md": DESIGN,
        "E4 v1/experiments/E4_02_history/scene.py":
            "e316a47a98bf7f1de558bb7f9837020ac8c74e124a66e3e9f8b21d7567a1d6eb",
        "E4 v1/experiments/E4_15_revisit/scene.py":
            "a8b80267983c78511b79728a949af4f100d640703063b0e643b1e5d9a72ea674",
        "experiments/E4_27_binding/bind.py":
            "5f62d0467754f7a3a058389b50df170ab780c604fcb72ee04220a6a75deb8abc"}
SPACE, DATA, TABLES = 4*2**30, 2**30, 64*2**20


def begin(limit, disk):
    path = Path(os.environ["E4_OUT"])
    check(not any(path.iterdir()) and os.environ["CUDA_VISIBLE_DEVICES"] == "" and
          0 < int((path.parent/"timeout").read_text()) <= limit and
          len(list(Path("/proc/self/task").iterdir())) == 1 and
          shutil.disk_usage(path).free >= disk, "CPU or disk budget")
    soft, hard = resource.getrlimit(resource.RLIMIT_AS)
    if soft == resource.RLIM_INFINITY or soft > SPACE:
        resource.setrlimit(resource.RLIMIT_AS, (SPACE, hard))
    for name, pin in PINS.items():
        pinned(ROOT/name, pin)
    return path


def finish(path, files, start, limit, disk, name, values):
    elapsed = time.monotonic()-start
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    stats = dict(**values, design=DESIGN, software=np.__version__, revision=os.environ["REV"],
                 hashes={k: digest((path/k).read_bytes()) for k in files},
                 seconds=elapsed, peak_kib=peak)
    check(elapsed < limit and peak*1024 < SPACE and
          sum(f.stat().st_size for f in path.iterdir()) +
          len(json.dumps(stats, indent=2, allow_nan=False).encode())+1 < disk, "over budget")
    write(path, name, stats)
    print(name, elapsed, peak, flush=True)


def proposal(old, current, rgb, poses):
    for f, t in ((old, 8), (current, 12)):
        check(f.tick == t and f.depth.shape == (60, 80) and f.valid[29].all()
              and f.meters_per_unit == 1. and f.error_m == 0 and f.pose_ok, "sensor")
        check(np.array_equal(f.camera_to_world[:3, :3], [[1, 0, 0], [0, 0, -1], [0, 1, 0]])
              and np.array_equal(f.camera_to_world[[0, 2], 3], [0, 1]), "camera orientation")
    check(np.array_equal(old.K, current.K) and current.camera_to_world[1, 3] == 0, "calibration")
    shift = float(current.camera_to_world[1, 3]-old.camera_to_world[1, 3])
    rows = [f.depth[29].copy() for f in (old, current)]
    stamp = digest(b"".join(x.astype("<f8").tobytes() for x in
                   (*rows, old.K, old.camera_to_world, current.camera_to_world, poses)))
    surface, pixels = project(*rows, old.K, shift, rgb, poses)
    return surface, pixels, stamp


def save(path, name, pixels):
    with (path/name).open("xb") as f:
        np.save(f, pixels, allow_pickle=False)
    return digest((path/name).read_bytes())


def run():
    start = time.monotonic()
    out = begin(300, DATA)
    from experiments.E4_27_binding.bind import frames, scene
    panel = Path(os.environ["PANEL"])
    logs = ROOT/"E4 v1/outputs"/LEDGERS[0][0]/"events.jsonl"
    check(not logs.is_symlink(), "linked history")
    with logs.open("rb") as stream:
        prefix = [stream.readline() for _ in range(50)]
    check(digest(b"".join(prefix)) == HISTORY_PIN, "history only")
    observations = table(map(json.loads, prefix), "encode", "seed world")
    check(set(observations) == set(product(SEEDS, WORLDS)), "history census")
    items = []
    for s, w in product(SEEDS, WORLDS):
        bundle = frames(s, w)
        record = observations[s, w]
        image = sensor(panel/"past"/f"{s}_{w}.npz", 13, record)[8].copy()
        for side in SIDES:
            tic = time.perf_counter_ns()
            surface, pixels, stamp = proposal(bundle[8], bundle[12], image, scene.positions(side))
            elapsed = time.perf_counter_ns()-tic
            name = f"sensor_{s}_{w}_{side}.npy"
            pin_arr = save(out, name, pixels)
            entry = dict(seed=s, world=w, side=side, surface=surface, rgb8=digest(image),
                         history=record["file_sha256"], calibration_and_depth=stamp, file=name,
                         file_sha256=pin_arr, payload=digest(pixels.tobytes()), bytes=pixels.nbytes,
                         projection_ns=elapsed)
            items.append(entry)
            print(json.dumps(entry, allow_nan=False), flush=True)
    check(len(items) == 96 and len(list(out.glob("*.npy"))) == 96, "proposal census")
    write(out, "proposals.jsonl", items)
    files = ["proposals.jsonl"]
    finish(out, files, start, 300, DATA, "seal.json",
           dict(inputs=PINS, ledger=HISTORY_PIN, proposals=96, colors=sum(r["bytes"] for r in items)))


if __name__ == "__main__":
    run()

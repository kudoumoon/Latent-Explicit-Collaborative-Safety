"""E4.45 CPU only. Read sealed natural and roundtrip clips, save no video."""
from itertools import product
import json
import os
from pathlib import Path
import time

import numpy as np

from experiments.E4_29_increment.run import (
    LEDGERS, SEEDS, SIDES, WORLDS, bits, check, digest, ledgers, table, write)
from experiments.E4_30_decode.score import SHAPE, load_capture, load_video, measure, references, template
from experiments.E4_38_reread.score import SCORES, previous_scores
from .bounds import bound_video, close
from .stats import analyze

ROOT = Path(__file__).resolve().parents[2]
SCENE = "a8b80267983c78511b79728a949af4f100d640703063b0e643b1e5d9a72ea674"
DESIGN = "5d904031801aa5a2ffa2840672b6b3d4a1f80a4be4702344ca0b0f1fefdd1eb2"
CAPTURE = "20d8a6fe661f2a8ae08ef00e3f91eb42cb2bfb254af14e713d50a3242eab556d"
CELLS = "647a642b256e3ffb82ed8944b5afd2bd398a9addb8500562e1b9aa53537f33da"


def old_cells():
    raw = (ROOT/"docs/goal/E4_43/data/cells.jsonl").read_bytes()
    check(digest(raw) == CELLS, "E4.43 archival identity")
    index = {}
    for c in map(json.loads, raw.splitlines()):
        if c["source"] == "natural":
            k = c["seed"], c["prefix"], c["side"], c["n"]
            check(k not in index and c["a"] == c["b"] and c["terminal"] == c["prefix"],
                  "E4.43 key")
            index[k] = c
    check(len(index) == 192, "E4.43 census")
    return index


def reference_check(refs):
    check(all(np.array_equal(r, r[::-1]) for r in refs), "no exact reversal")
    check(np.array_equal(refs[0][0], refs[1][0]), "current mismatch")


def verify_score(measured, old):
    check(all(v == old[k] for k, v in measured.items()), "old E4.30 score")


def evaluate(folder, panel):
    entries, seal = load_capture(folder)
    scores = previous_scores(seal)
    cells = old_cells()
    check(digest((ROOT/"E4 v1/experiments/E4_15_revisit/scene.py").read_bytes()) == SCENE,
          "command implementation")
    from experiments.E4_15_revisit.scene import positions
    for side, sign in (("left", -1), ("right", 1)):
        loc = positions(side)
        ref = sign*.46*np.sin(np.pi*np.arange(17)/16)**2
        check(np.array_equal(loc, loc[::-1]) and np.abs(loc-ref).max() < 1e-14, "command")
    targets = table(ledgers()[0], "target", "seed side bit")
    data, pairs, controls = [], [], []
    raw = (ROOT/"docs/goal/E4_30/score/scores.jsonl").read_bytes()
    check(digest(raw) == SCORES, "E4.30 frozen controls")
    static = table(map(json.loads, raw.splitlines()), "current", "seed world side n")
    ranks, accuracies = [], []
    started = time.monotonic()
    origins = {}
    for seed, side in product(SEEDS, SIDES):
        refs = references(panel, targets, seed, side)
        reference_check(refs)
        initial = digest(refs[0][0].tobytes())
        check(origins.setdefault(seed, initial) == initial and all(
            targets[seed, side, b]["first"] == initial for b in (0, 1)), "shared endpoint")
        tpl = template(refs)
        still = np.broadcast_to(refs[0][0].astype(float)/255, SHAPE)
        seen = {}
        for world in WORLDS:
            bit = bits(world, side)
            k = seed, world, side, None
            current = measure(still, refs, tpl, bit)
            verify_score(current, static[k])
            rt = load_video(folder, entries[k])
            measured = measure(rt, refs, tpl, bit)
            verify_score(measured, scores[k])
            del rt
            other = bits(world, "right" if side == "left" else "left")
            seen[other, bit] = measured["p"]
            accuracies.append(measured["accuracy"])
            controls.append(dict(seed=seed, world=world, side=side, bit=bit, current=current,
                                 roundtrip=measured, rgb=entries[k]["rgb"]))
            for n in (0, 1):
                case = seed, world, side, n
                info = dict(seed=seed, world=world, side=side, n=n)
                video = load_video(folder, entries[case])
                old = scores[case]
                verify_score(measure(video, refs, tpl, bit), old)
                cell = cells[case]
                check(cell["N"] == 3*old["pixels"] and cell["terms"]["p"] == old["p"],
                      "projection normalization")
                terms = cell["terms"]
                values, times, area = bound_video(
                    video, refs, bit, old, terms["frame7"]-terms["frame9"])
                del video
                data.append(dict(**info, **values, current=current["future_mse"],
                                 current_local=current[("mse_off", "mse_on")[bit]],
                                 rgb=entries[case]["rgb"]))
                pairs.append(dict(**info, times=times, area=area))
        for opposite in (0, 1):
            diff = seen[opposite, 1] - seen[opposite, 0]
            ranks.append(float(diff > 0)+.5*(diff == 0))
        print(seed, side, len(data), time.monotonic()-started, flush=True)
    check(len(ranks) == 48 and len(accuracies) == len(controls) == 96 and
          len(data) == len(pairs) == 192, "panel census")
    calibration = dict(correct=sum(accuracies), n=len(accuracies), wins=sum(ranks), pairs=len(ranks))
    return data, pairs, controls, calibration


def main():
    start = time.monotonic()
    root, folder, panel = (Path(os.environ[k]) for k in ("E4_OUT", "DECODED", "PANEL"))
    check(not any(root.iterdir()) and os.environ["CUDA_VISIBLE_DEVICES"] == ""
          and all(os.environ[k] == "1" for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS",
                                                 "MKL_NUM_THREADS")), "fresh CPU run")
    check(digest(Path(__file__).with_name("design.md").read_bytes()) == DESIGN and
          os.environ["CAPTURE_PIN"] == CAPTURE and
          (root.parent/"packages").read_bytes() == (folder.parent/"packages").read_bytes(),
          "protocol or environment")
    data, pairs, checks, calibration = evaluate(folder, panel)
    files = {}
    for name, values in (("clips", data), ("pairs", pairs), ("controls", checks)):
        write(root, name+".jsonl", values)
        files[name+".jsonl"] = digest((root/(name+".jsonl")).read_bytes())
    check(calibration["correct"] >= .9*96 and calibration["wins"] >= .9*48, "calibration")
    result = analyze(data)
    summary = dict(calibration=calibration, result=result, files=files, ledgers=LEDGERS,
                   design=DESIGN, scene=SCENE, scores=SCORES, capture=CAPTURE, cells=CELLS,
                   numpy=np.__version__, seconds=time.monotonic()-start)
    write(root, "summary.json", summary)
    check(sum(f.stat().st_size for f in root.iterdir()) <= 64*2**20, "disk budget")
    print("invest", result["invest"], "pixel", result["pixel_has_repair"])


if __name__ == "__main__":
    main()

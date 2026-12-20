"""Score a sealed sensor-only proposal. All target lookups occur in this process."""
from itertools import product
import json
import os
from pathlib import Path
import time

import numpy as np

from experiments.E4_29_increment.run import (SEEDS, SIDES, WORLDS, bits, check, digest,
                                              ledgers, read, table, write)
from experiments.E4_30_decode.score import (load_capture, load_video, references, template)
from experiments.E4_38_reread.score import previous_scores
from experiments.E4_44_codec_null.common import CAPTURE, pinned
from .measure import segment, spatial
from .prepare import DESIGN, HISTORY_PIN, PINS, ROOT, TABLES, begin, finish
from .sensor import ARMS, HEIGHT
from .stats import analyze

INPUTS = ROOT/"docs/goal/E4_49/inputs"
RECEIPT = "7d1ca6a500968f354777e0338620a429fa331d5cbf3d4804979c6b52fda2b165"


def open_pixels(folder, row):
    widths = row["surface"]["stripes"]
    shape = (HEIGHT, sum(r[0] for r in widths), 3)
    arr = read(folder/row["file"], shape, np.float32, row["file_sha256"])
    check(arr.nbytes == row["bytes"] and digest(arr.tobytes()) == row["payload"] and
          np.all((arr >= 0) & (arr <= 1)), "sealed RGB")
    return arr


def inputs(folder):
    rec = json.loads(pinned(INPUTS/"record.json", RECEIPT))
    check(folder.parent.name == rec["run"] and (folder.parent/"exit").read_text().strip() == "0"
          and rec["exit"] == 0 and rec["stage"] == "E4_49_sensor_challenge" and
          (folder.parent/"commit").read_text().strip() == rec["commit"], "input lineage")
    pin = os.environ["SENSOR_PIN"]
    check(pin == rec["files"]["seal.json"], "sensor pin")
    seal = json.loads(pinned(folder/"seal.json", pin))
    check(seal["revision"] == rec["commit"] and seal["inputs"] == PINS and
          seal["design"] == DESIGN and seal["ledger"] == HISTORY_PIN and
          seal["hashes"]["proposals.jsonl"] == rec["files"]["proposals.jsonl"], "wrong seal")
    body = pinned(folder/"proposals.jsonl", seal["hashes"]["proposals.jsonl"])
    rows = {}
    for row, key in zip(map(json.loads, body.splitlines()), product(SEEDS, WORLDS, SIDES), strict=True):
        seed, world, side = key
        sf = row["surface"]
        check(key == (row["seed"], row["world"], row["side"]) and
              row["file"] == f"sensor_{seed}_{world}_{side}.npy" and
              sf["sign"] == (-1 if side == "left" else 1) and
              len(sf["stripes"]) == 17 and sf["stripes"] == sf["stripes"][::-1], "input order")
        open_pixels(folder, row)
        rows[key] = row
    check(len(rows) == seal["proposals"] == len(list(folder.glob("*.npy"))) == 96 and
          sum(r["bytes"] for r in rows.values()) == seal["colors"], "array census")
    for (s, w, side), row in rows.items():
        other = rows[s, w, SIDES[1-SIDES.index(side)]]
        check(row["surface"]["opposite"] == other["surface"]["outer"]
              and row["history"] == other["history"] and row["rgb8"] == other["rgb8"],
              "counterpart sensor")
    return rows


def evaluate(sensor, panel, decoded):
    proposed = inputs(sensor)
    check(os.environ["CAPTURE_PIN"] == CAPTURE, "E4.30 capture")
    entries, capture = load_capture(decoded)
    scores = previous_scores(capture)
    old = ledgers()[0]
    encodings = table(old, "encode", "seed world")
    targets = table(old, "target", "seed side bit")
    output = []
    for seed, side in product(SEEDS, SIDES):
        refs = references(panel, targets, seed, side)
        spec = template(refs)
        for world in WORLDS:
            key = seed, world, side
            source = proposed[key]
            check(source["history"] == encodings[seed, world]["file_sha256"], "history hash")
            surface = source["surface"]
            pixels = open_pixels(sensor, source)
            masks = spatial(surface, spec[0])
            truth = bits(world, side)
            for n in (0, 1):
                k = (*key, n)
                video = load_video(decoded, entries[k])
                arm_data = {name: segment(video, surface, pixels, refs, spec, truth,
                                          scores[k], name, masks) for name in ARMS}
                check(arm_data["native"]["rgb"] == entries[k]["rgb"], "native video changed")
                record = dict(key=k, source=source["file_sha256"], outer=surface["outer"],
                              opposite=surface["opposite"], mask=masks[2], arms=arm_data)
                output.append(record)
                print(json.dumps(record, allow_nan=False), flush=True)
                del video
        print("completed", seed, side, flush=True)
    return output


def main():
    start = time.monotonic()
    path = begin(900, TABLES)
    rows = evaluate(Path(os.environ["SENSOR"]), Path(os.environ["PANEL"]),
                    Path(os.environ["DECODED"]))
    write(path, "segments.jsonl", rows)
    result, pairs = analyze(rows)
    write(path, "pairs.jsonl", pairs)
    result.update(proposals=os.environ["SENSOR_PIN"], receipt=RECEIPT, original=CAPTURE)
    finish(path, ["segments.jsonl", "pairs.jsonl"], start, 900, TABLES, "summary.json", result)
    print(result["full"]["decisions"])


if __name__ == "__main__":
    main()

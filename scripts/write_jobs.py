"""E4.50 post-child validation and cross-process input binding. No GPU imports."""
import json
import math
import os
from pathlib import Path

from experiments.E4_50_write_order.protocol import (
    ARMS, CELLS, DESIGN, DOC, FEATURES, NATURAL, PILOT, WEIGHTS, check,
    configurations, digest, pinned, selection, sources, stem, table, validate_trace)
from experiments.E4_44_codec_null.common import ROUNDTRIP

FIELDS = ("seed", "world", "side", "n", "arm")
WRITE = "experiments.E4_50_write_order.generate"
DISPLAY = "experiments.E4_50_write_order.display"
CALIBRATE = "experiments.E4_50_write_order.calibrate"
STAGE = {"write_probe": "E4_50_write_probe", "display_probe": "E4_50_display_probe",
         "write": "E4_50_write_order", "display": "E4_50_display"}
PROMPT = ["39b78f2bbb88d8cfc7ef65c692f472c38ba3814e3ba3390ff18a225545dbe75e",
          "12acb1cb21173810fd9d0a0e94a2652a92f44e35fd482038f841bb45b94a54e7"]


def key(row):
    return key_4(row)+(row["arm"],)


def key_4(row):
    return tuple(row[k] for k in FIELDS[:4])


def stage(events, label):
    return [r for r in events if r.get("stage") == label]


def hashed(s):
    return isinstance(s, str) and len(s) == 64 and len(bytes.fromhex(s)) == 32


def original(calibration=False):
    name, pin = ("roundtrip", ROUNDTRIP) if calibration else ("natural", NATURAL)
    raw = pinned(DOC/"E4_30/capture"/(name+".jsonl"), pin)
    return table(map(json.loads, raw.splitlines()), name, "seed world side n")


def values(data, name, pin):
    return list(map(json.loads, pinned(data/name, pin).splitlines()))


def boundaries(data, seal, index, pilot):
    lines = (data/"events.jsonl").read_bytes().splitlines(keepends=True)
    check(lines and seal["shard"] == index and seal["engineering"] is pilot and
          seal["design"] == DESIGN and seal["events_before_end"] == digest(b"".join(lines[:-1]))
          and 0 < seal["allocated"] <= seal["reserved"], "seal chronology")


def check_drift(row, pilot):
    for block in ("H", "G"):
        matrix = row[block]
        check(len(matrix) == 54 and all(set(layer) == {"k_vision", "v_vision"} and
              all(len(pair) == 2 and all(math.isfinite(v) and v >= 0 for v in pair)
                  for pair in layer.values()) for layer in matrix), "per-layer drift")
        check(all(v == 0 for pair in matrix[0].values() for v in pair), "first layer")
        if pilot:
            check(any(v > 0 for layer in matrix[1:] for pair in layer.values() for v in pair),
                  "intervention not distinct")


def generation(data, index, seal, events, pilot):
    boundaries(data, seal, index, pilot)
    rows = values(data, "generations.jsonl", seal["generations"])
    panel = configurations(index, pilot)
    check(rows == stage(events, "generation") and
          [key(r) for r in rows] == [(*k, arm) for k in panel for arm in ARMS] and
          len(rows) == seal["rows"] and seal["prompt_hash"] == PROMPT, "generation sequence")
    start, = stage(events, "start")
    rotary, = stage(events, "rotary")
    check(start["weights"] == WEIGHTS and start["features"] == FEATURES and
          start["design"] == DESIGN and start["engineering"] is pilot and
          start["dtype"] == "torch.bfloat16" and rotary["prompt_hash"] == PROMPT and
          len(rotary["tables"]) == 3, "model and schedule")
    _, measured, queries, finals = sources()
    held = stage(events, "measured")
    check([(r["seed"], r["world"]) for r in held] == [k[:2] for k in panel if k[-1] == 0],
          "observed histories")
    for r in held:
        check(all(r[k] == v for k, v in measured[r["seed"], r["world"]].items()
                  if k not in ("stage", "seconds")), "source mismatch")
    if pilot:
        repeat, = stage(events, "first_replay")
        control, = stage(events, "separate_check")
        check(repeat["trace"] == finals[PILOT]["trace"] and
              repeat["endpoint"] == finals[PILOT]["saved"]["final"]["native"] and
              repeat["noise"] == queries[PILOT]["noise"] and control["layers"] == 54
              and hashed(control["signature"]), "first replay or separate negative control")
    else:
        check(not stage(events, "first_replay") and not stage(events, "separate_check"),
              "unplanned extra compute")
    seen, files, noise = {}, {}, {}
    for r in rows:
        s, w, side, n, arm = k = key(r)
        past = measured[s, w]
        camera = queries[k[:4]]
        check(r["offset"] == 8 and r["text"] == past["text"] and r["measured"] == past["kv"]
              and r["noise_seed"] == 450000+s and hashed(r["noise"]) and
              noise.setdefault(s, r["noise"]) == r["noise"] and
              all(r[f] == camera[f] for f in ("view_x", "code")), "query identity")
        if arm == "history" and n == 1:
            ref = seen[s, w, side, 0, arm]
            check(r["alias"] == 0 and all(r[f] == ref[f] for f in r if f not in ("n", "alias"))
                  and "file" not in r and "saved" not in r, "alias")
        else:
            name = "final_"+stem(k)+".npy"
            check(r["alias"] is None and r["file"] == name and hashed(r["cache"]) and
                  r["prefix"] == (1 if arm == "history" else 2)*CELLS and
                  (r["cache"] == past["kv"] and r["G"] is None if arm == "history" else
                   r["G"] == finals[k[:4]]["saved"]["final"]["native"]), "cache identity")
            pin = r["saved"]["final"]
            validate_trace(r["trace"], r["noise"], pin)
            files[name] = pin["digest"]
        seen[k] = r
    check(len(files) == seal["endpoints"] == (4 if pilot else 56), "real endpoint count")
    reverse = stage(events, "reverse")
    check([key(r) for r in reverse] == ([(*PILOT, arm) for arm in reversed(ARMS)]
          if PILOT in panel else []), "reverse order")
    for r in reverse:
        check(all(r[k] == seen[key(r)][k] for k in ("cache", "trace", "noise", "prefix", "G")),
              "reverse signatures")
    drift = stage(events, "drift")
    check([(key_4(r), r["reverse"]) for r in drift] ==
          [(k, flag) for k in panel for flag in ((False, True) if k == PILOT else (False,))],
          "drift census")
    for r in drift:
        check_drift(r, pilot)
    check(not reverse or all(drift[0][label] == drift[1][label] for label in ("H", "G")),
          "reverse drift")
    check([r["seed"] for r in stage(events, "checkpoint")] ==
          sorted({k[0] for k in panel}), "layout completion")
    return files


def upstream(pilot, verify_files):
    """Only completed, verified generation shards may feed a decoder."""
    from scripts.series_check import verify_outputs
    family = "write_probe" if pilot else "write"
    base = Path(os.environ["W"])/"E4 v2/outputs"/STAGE[family]
    pairs = json.loads(os.environ["E450_INPUTS"])
    check(len(pairs) == (1 if pilot else 6), "generation count")
    result = {}
    for i, (name, pin) in enumerate(pairs):
        run = base/name
        data = run/"data"
        check(Path(name).name == name and name.startswith("run_") and
              not run.is_symlink() and not data.is_symlink() and
              (run/"exit").read_text().strip() == "0" and
              json.loads((run/"verified.json").read_bytes())["manifest"] == pin,
              "unverified generation")
        seal = json.loads(pinned(data/"seal.json", pin))
        check(seal["engineering"] is pilot and seal["shard"] == i, "shard identity")
        if verify_files:
            check(verify_outputs(run, family, i)["manifest"] == pin, "generation files")
        for r in values(data, "generations.jsonl", seal["generations"]):
            check(key(r) not in result, "repeated key")
            result[key(r)] = (data, r)
    return result


def display(data, index, seal, events, pilot):
    boundaries(data, seal, index, pilot)
    rows = values(data, "videos.jsonl", seal["videos"])
    natural, controls = selection(index, pilot)
    first = json.loads(pinned(data/"natural.json", seal["natural"]))
    check([key(r) for r in rows] == natural+controls and rows == stage(events, "video") and
          first["rows"] == rows[:len(natural)] and len(rows) == seal["rows"] and
          seal["allocated"] >= first["allocated"] and seal["reserved"] >= first["reserved"],
          "display and calibration census")
    partition = [r.get("stage") for r in events if r.get("stage") in
                 ("video", "natural_sealed", "calibration_start")]
    check(partition == ["video"]*len(natural)+["natural_sealed", "calibration_start"]+
          ["video"]*len(controls), "calibration order")
    before, = stage(events, "natural_sealed")
    after, = stage(events, "calibration_start")
    check(before["sha256"] == after["sha256"] == seal["natural"] and
          before["pid"] != after["pid"], "isolated workers")
    references = {**original(), **original(True)}
    files = {}
    for r in rows:
        k = key(r)
        ref = references[k[:4]]
        name = "video_"+stem(k)+".npy"
        check(r["file"] == name and r["dtype"] == "torch.float16" and
              r["prefix"] == ref["y"] and r["first_z"] == ref["z"] and
              all(hashed(r[t]) for t in ("z", "y", "rgb", "file_sha256")), "decode identity")
        files[name] = r["file_sha256"]
    return files

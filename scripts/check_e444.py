"""Audit E4.44 from public ledgers. Raw pixel checks remain in the private score run."""
import argparse
import json
from itertools import product

import numpy as np

from experiments.E4_29_increment.run import LEDGERS, SEEDS, SIDES, check, digest, ledgers, table
from experiments.E4_30_decode.score import credit
from experiments.E4_44_codec_null.common import (BASE, BUDGET, CAPTURE, CELLS, DESIGN, GPU,
    GROUPS, NATIVE, PANEL, REFERENCE, ROUNDTRIP, SCORES, identity, pinned, worlds)
from experiments.E4_44_codec_null.score import old_scores
from experiments.E4_44_codec_null.stats import group, summarize
from experiments.E4_47_switch_bound.run import compare, lines

DOC = BASE/"docs/goal"
HERE = DOC/"E4_44"


def package(stage, names):
    root = HERE/stage
    rec = json.loads((root/"record.json").read_bytes())
    check(rec["stage"] == "E4_44_codec_null" and rec["exit"] == 0 and
          set(rec["files"]) == set(names), "unexpected run")
    return rec, {k: pinned(root/k, pin) for k, pin in rec["files"].items()}


def matches(row, fields):
    check(all(row[k] == v for k, v in fields.items()), "field mismatch " + str(list(fields)))


def audit_capture():
    rec, files = package("capture", ["events.jsonl", "capture.json", "encodings.jsonl", "cells.jsonl"])
    seal = json.loads(files["capture.json"])
    matches(seal, dict(encoded=96, clips=144, reused=48, design=DESIGN, panel=PANEL, gpu=GPU,
                       e415=LEDGERS[0][1], e430=CAPTURE, roundtrip=ROUNDTRIP, native=NATIVE,
                       revision=rec["commit"], encodings=digest(files["encodings.jsonl"]),
                       cells=digest(files["cells.jsonl"])))
    check(0 < seal["seconds"] <= int(rec["timeout"]) <= 2400 and
          0 < seal["allocated"] <= seal["reserved"] and 0 < seal["bytes"] < BUDGET,
          "capture budget")
    events = files["events.jsonl"].splitlines(keepends=True)
    check(json.loads(events.pop()) == dict(stage="end", **seal) and
          digest(b"".join(events)) == seal["events_before_end"], "event seal")
    events = iter(map(json.loads, events))
    check(next(events) == dict(module="vae", tensors=218, dtype="torch.float32") and
          next(events) == dict(stage="begin", **NATIVE), "precision or model mismatch")
    source = ledgers()[0]
    histories = table(source, "encode", "seed world")
    targets = table(source, "target", "seed side bit")
    raw = pinned(DOC/"E4_30/capture/roundtrip.jsonl", ROUNDTRIP)
    controls = table(lines(raw), "roundtrip", "seed world side n")
    cells, enc = lines(files["cells.jsonl"]), lines(files["encodings.jsonl"])
    check(len(enc) == 48 and len(cells) == 192, "capture census")
    for i, key in enumerate(GROUPS):
        seed, side, other = key
        pair = worlds(side, other)
        fixed = targets[seed, side, 0]
        matches(enc[i], dict(stage="encoded", **identity(key)))
        check(next(events) == enc[i] and len(enc[i]["streams"]) == 2, "encoding order")
        streams = enc[i]["streams"]
        for b, world in enumerate(pair):
            h = histories[seed, world]
            matches(streams[b], dict(b=b, world=world, history_file=h["file_sha256"],
                    history_rgb=h["rgb"], current=h["last"], future_bit=0,
                    future_file=fixed["file_sha256"], future_rgb=fixed["rgb"], past=h["z"]))
            check(h["last"] == fixed["first"], "splice")
        check(streams[0]["history_rgb"] != streams[1]["history_rgb"] and
              streams[0]["z"] == controls[seed, pair[0], side, None]["z"], "invalid counterfactual")
        for j, (a, b) in enumerate(CELLS):
            row = cells[4*i+j]
            ref = controls[seed, pair[a], side, None]
            check(next(events) == row, "cell order")
            matches(row, dict(stage="cell", **identity(key), a=a, b=b, bit=0, world=pair[a],
                    source=pair[b], past=ref["past"], end=streams[b]["end"], prefix=ref["prefix"],
                    dtype="torch.float16", reused=a == b == 0))
            if a == b:
                check(row["z"] == streams[b]["z"], "uncrossed latent")
            if row["reused"]:
                matches(row, {k: ref[k] for k in ("rgb", "y", "file_sha256", "file")})
        matches(next(events), dict(stage="checked", group=list(key)))
    for name, count in (("encodings", 48), ("cells", 192)):
        check(next(events) == dict(stage="sealed", name=name, count=count, sha256=seal[name]),
              "table seal")
    check(not list(events), "trailing event")
    return rec, seal, enc, cells


def check_score(row, pixels):
    p = row["mse_off"]-row["mse_on"]
    check(row["bit"] == 0 and row["p"] == p and row["accuracy"] == credit(-p) and
          0 <= row["mse_off"] <= 1 and 0 <= row["mse_on"] <= 1 and row["pixels"] == pixels and
          len(row["per_frame"]) == 17 and np.isfinite(row["per_frame"]).all() and
          row["first"] == row["per_frame"][0] and
          abs(row["mse"]-np.mean(row["per_frame"])) < 1e-12 and
          abs(row["future_mse"]-np.mean(row["per_frame"][1:])) < 1e-12, "incorrect null score")
    return p


def replay():
    capture, seal, enc, originals = audit_capture()
    names = ["templates", "controls", "cells", "groups"]
    rec, files = package("score", ["summary.json", *[k+".jsonl" for k in names]])
    stats = json.loads(files.pop("summary.json"))
    matches(stats, dict(capture=seal, capture_sha256=capture["files"]["capture.json"],
                       files={k: digest(files[k+".jsonl"]) for k in names},
                       scores30=SCORES, groups34=REFERENCE))
    check(capture["end"] <= rec["start"] and 0 < stats["seconds"] <= int(rec["timeout"]) <= 600,
          "score budget or chronology")
    templates, controls, cells, saved = (lines(files[k+".jsonl"]) for k in names)
    check([len(v) for v in (templates, controls, cells, saved)] == [24, 96, 192, 48] and
          [(r["seed"], r["side"]) for r in templates] == list(product(SEEDS, SIDES)), "score census")
    old, ref = old_scores()
    updated = []
    for i, key in enumerate(GROUPS):
        seed, side, opposite = key
        matrix, baseline = np.empty((2, 2)), []
        for b, world in enumerate(worlds(side, opposite)):
            control = controls[2*i+b]
            matches(control, dict(**identity(key), world=world, bit=b))
            row = old[seed, world, side, None]
            matches(control, {k: v for k, v in row.items() if k not in ("stage", "n")})
            baseline.append(control["p"])
        for j, (a, b) in enumerate(CELLS):
            score, original = cells[4*i+j], originals[4*i+j]
            matches(score, dict(**identity(key), a=a, b=b, rgb=original["rgb"],
                                reused=original["reused"]))
            matrix[a, b] = check_score(score, templates[i//2]["rgb_count"]//3)
        updated.append(group(key, matrix, baseline, ref, enc[i]["r_l2"]))
    compare(updated, saved)
    result = summarize(updated)
    compare(result, {k: stats[k] for k in result})
    return result["decision"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--capture", action="store_true")
    if parser.parse_args().capture:
        receipt, *_ = audit_capture()
        print(receipt["run"], receipt["files"]["capture.json"])
    else:
        print(json.dumps(replay(), sort_keys=True))

"""Verify E4.38 shard lineage and report actual changes and costs, without GPU calls."""
import argparse
from collections import Counter
from itertools import product
import json
from math import isfinite
from pathlib import Path

import numpy as np

from experiments.E4_29_increment.run import SEEDS, check, digest, ledgers, table
from experiments.E4_38_reread.routes import ARMS, cases
from experiments.E4_38_reread.score import FIELDS, evaluate
from experiments.E4_47_switch_bound.run import audit_rows, compare, lines, manifest, pinned

ROOT = Path(__file__).resolve().parents[1] / "docs/goal/E4_38"
HEADER = (*FIELDS, "arm")
ENDPOINTS = (48, 52, 48, 44, 62, 52)
VIDEOS = (124, 134)


def validate_attention(row, targets, zero):
    a = row["attention"]
    check(a["targets"] == targets and a["zero"] is zero, "target or zero-strength mismatch")
    expected = targets * 2 * 16 * 128
    check(0 <= a["nonzero"] <= a["total"] == expected, "attention elements")
    if not targets:
        check(set(a) == {"targets", "zero", "nonzero", "total"}, "unexpected empty-set values")
        return
    check(0 <= a["changed_rows"] <= targets and
          a["changed_rows"] <= a["nonzero"] <= 4096 * a["changed_rows"], "changed rows")
    lo, hi = a["mass_range"]
    heads = np.asarray(a["mass_per_head"])
    check(heads.shape == (2, 16) and 0 <= lo <= hi <= 1.00001 and
          ((heads >= lo - 1e-6) & (heads <= hi + 1e-6)).all() and
          abs(float(heads.mean()) - a["mean_mass"]) < 1e-6, "history distribution")
    quantities = [a["delta_rms"], a["rounded_rms"], *a["fp64_max"]]
    check(len(quantities) == 5 and all(isfinite(v) and v >= 0 for v in quantities),
          "precision checks")


def load(folder):
    record = json.loads((folder / "record.json").read_bytes())
    check(record["exit"] == 0 and record["stage"] == "E4_38_reread", "failed or unrelated run")
    files = {k: pinned(folder / k, v) for k, v in record["files"].items()}
    return record, files


def captures(kind, part, route_pin):
    record, files = load(ROOT / kind / str(part))
    child = record["child_exit"]
    check(child["code"] == 0 and 0 < child["seconds"] < int(record["timeout"]) + 2,
          "nonzero or incomplete child")
    raw = files["seal.json"]
    seal, events = json.loads(raw), lines(files["events.jsonl"])
    check(seal["routes"] == route_pin and events[-1] == dict(stage="end", **seal), "seal drift")
    key = "generations" if kind == "generation" else "videos"
    body = files[key + ".jsonl"]
    check(digest(body) == seal[key], "capture ledger")
    rows = lines(body)
    compared = rows if kind == "generation" else [dict(stage="video", **r) for r in rows]
    check(compared == [r for r in events if r.get("stage") == kind] and
          len(rows) == seal["rows"], "capture or event count")
    return rows, events, seal, digest(raw), record


def metadata():
    ops, _, native, rp = manifest()
    initial, later = ledgers()
    first = table(initial, "query", " ".join(FIELDS))
    final = table((r for r in later if r.get("arm") == "final"), "query", " ".join(FIELDS))
    prompt, = [r["prompt_hash"] for r in initial if r.get("stage") == "end"]
    return ops, native, rp, first, final, prompt


def entry(row, key, op, first, final):
    check(tuple(row[k] for k in HEADER) == key and row["alias"] == op["alias"]
          and row["operator"] == op["operator"], "generation order or arm")
    if op["alias"] is not None:
        check(set(row) == {*HEADER, "operator", "stage", "alias"}, "alias did physical work")
        return
    ref, end = first[key[:-1]], final[key[:-1]]
    trace, hashes = row["trace"], row["hashes"]
    check(len(trace) == 4 and row["file"] == "final_" + "_".join(map(str, key)) + ".npy"
          and row["saved"]["final"]["native"] == trace[-1]["after"]
          and row["seconds"] > 0 and isfinite(row["seconds"]), "generation evidence")
    for step, expected in zip(trace, end["trace"], strict=True):
        check(all(step[k] == expected[k] for k in ("i", "t", "velocity_dtype")),
              "time integration or precision")
    check(trace[0]["input"] == ref["input"] and trace[0]["before"] == ref["noise"]
          and all(trace[j]["before"] == trace[j-1]["after"] for j in (1, 2, 3))
          and all(hashes[k] == ref["hashes"][k] for k in ("0", "13")), "matched inputs")
    if key[-1] == "native":
        check(trace == end["trace"] and row["saved"]["final"] == end["saved"]["final"]
              and hashes == ref["hashes"], "native replay")


def generation(part, inputs):
    rows, events, seal, pin, record = captures("generation", part, inputs[2])
    ops, _, _, first, final, prompt = inputs
    seeds = SEEDS[2*part:2*part+2]
    check(seal["shard"] == part and seal["prompt_hash"] == prompt and
          sum(r["alias"] is None for r in rows) == seal["endpoints"] == ENDPOINTS[part]
          and [(e["seed"], e["n"]) for e in events if e.get("stage") == "checkpoint"]
          == [(seeds[0], 32), (seeds[1], 64)], "shard checks")
    physical = {}
    expected = [(*k, n, a) for k, n, a in product(cases(seeds), (0, 1), ARMS)]
    for row, key in zip(rows, expected, strict=True):
        op = ops[(*key[:3], key[-1])]
        entry(row, key, op, first, final)
        if row["alias"] is not None:
            source = physical[(*key[:-1], row["alias"])]
            check(row["operator"] == source["operator"], "wrong alias")
        else:
            physical[key] = row
            proxy = ops[(*key[:3], "indexed")] if key[-1] == "native" else op
            validate_attention(row, len(proxy["pairs"]), key[-1] == "native")
            if key[-1] == "indexed":
                # The zero-strength native counter records the same *proposed* change.
                probe = physical[(*key[:-1], "native")]["attention"]
                compare({**probe, "zero": False}, row["attention"])
    reverse = [e for e in events if e.get("stage") == "reverse"]
    order = [(*k, 0, "indexed") for k in reversed(list(cases([SEEDS[0]])))] if not part else []
    for r, key in zip(reverse, order, strict=True):
        check(tuple(r[k] for k in HEADER) == key and r["hashes"] == physical[key]["hashes"]
              and r["trace"] == physical[key]["trace"][0] and
              r["operator"] == physical[key]["operator"], "reverse replay")
    return rows, pin, resource_row(record, seal)


def resource_row(record, seal):
    child = record["child_exit"]
    return dict(run=record["run"], wait=record["launch"]["wait"], seconds=child["seconds"],
                peak=child["peak"], available_min=child["reserve"], **{
                    k: seal[k] for k in ("allocated", "reserved")})


def diagnostics(rows):
    """Numerics and timing for distinct forward executions, never counts alias work twice."""
    report = {}
    for arm, label in product(ARMS, ("all", "wall", "open")):
        subset = [r for r in rows if r["arm"] == arm and
                  (label == "all" or (r["world"] == "O") == (label == "open"))]
        computed = [r for r in subset if r["alias"] is None]
        proposed = [r["attention"] for r in computed if r["attention"]["targets"]]
        measurements = np.array([r["seconds"] for r in computed])
        counts = Counter(r["alias"] for r in subset if r["alias"] is not None)
        nonzero = sum(a["nonzero"] for a in proposed)
        total = sum(a["total"] for a in proposed)
        actual = arm != "native"
        out = dict(requests=len(subset), physical=len(computed), aliases=dict(counts),
                   seconds=float(measurements.sum()),
                   median_seconds=float(np.median(measurements)) if computed else None,
                   zero_strength=not actual, proposed_slots=total, proposed_nonzero=nonzero,
                   applied_nonzero=nonzero if actual else 0,
                   applied_rows=sum(a["changed_rows"] for a in proposed) if actual else 0,
                   targeted=sum(a["targets"] for a in proposed) if actual else 0)
        if proposed:
            heads = np.array([a["mass_per_head"] for a in proposed])
            out.update(mean_mass_per_head=heads.mean(0).tolist(),
                       mean_mass=float(heads.mean()), proposed_fraction=nonzero / total,
                       proposed_rms=float(np.mean([a["delta_rms"] for a in proposed])),
                       rounded_rms=float(np.mean([a["rounded_rms"] for a in proposed])),
                       max_fp64_absolute=np.max([a["fp64_max"] for a in proposed], axis=0).tolist())
        report.setdefault(arm, {})[label] = out
    return report


def decoded(all_rows, pins, route_pin):
    all_videos = []
    video_pins = []
    resources = []
    for i in range(2):
        rows, _, seal, pin, record = captures("video", i, route_pin)
        check(seal["part"] == i and seal["generations"] == pins[3*i:3*i+3]
              and sum("file" in r for r in rows) == seal["clips"] == VIDEOS[i], "video lineage")
        all_videos.extend(rows)
        video_pins.append(pin)
        resources.append(resource_row(record, seal))
    for row, video in zip(all_rows, all_videos, strict=True):
        expected_file = row["arm"] != "native" and row["alias"] is None
        check(all(row[k] == video[k] for k in (*HEADER, "alias")) and
              ("file" in video) == expected_file, "video pairing")
    return all_videos, video_pins, resources


def audit():
    inputs = metadata()
    records, pins, resources = [], [], []
    for part in range(6):
        rows, pin, use = generation(part, inputs)
        records.extend(rows)
        pins.append(pin)
        resources.append(use)
    check(len(records) == 384 and len(set(pins)) == 6, "full generation census")
    videos, video_pins, decode_cost = decoded(records, pins, inputs[2])
    _, files = load(ROOT / "score")
    scores = lines(files["scores.jsonl"])
    saved = json.loads(files["summary.json"])
    check([p["seal"] for p in saved["shards"]] == video_pins, "score sources")
    lookup = audit_rows(scores, inputs[0], inputs[1])
    for video in videos:
        key = tuple(video[k] for k in HEADER)
        if "file" in video:
            check(lookup[key]["rgb"] == video["rgb"], "scored RGB identity")
    measured, pairs = evaluate(scores, lines(files["roundtrip.jsonl"]))
    compare(measured, {k: saved[k] for k in measured})
    compare(pairs, lines(files["pairs.jsonl"]))
    return dict(generation=resources, decode=decode_cost,
                decoding_seconds=sum(r.get("seconds", 0.) for r in videos),
                physical_generation=diagnostics(records),
                logic_rows=len(records), additional_clips=sum(VIDEOS), gates=measured["gates"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--generation", type=int, choices=range(6))
    args = cli.parse_args()
    if args.generation is None:
        print(json.dumps(audit(), indent=2, allow_nan=False))
    else:
        _, identity, evidence = generation(args.generation, metadata())
        print(json.dumps(dict(seal=identity, **evidence), allow_nan=False))

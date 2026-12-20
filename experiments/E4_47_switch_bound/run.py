"""Public replay of E4.47 from the complete and reviewed E4.38 export only."""
from itertools import product
import json
import os
from pathlib import Path
import resource
import sys
import time

import numpy as np

from experiments.E4_29_increment.run import SEEDS, check, digest, write
from experiments.E4_30_decode.score import SHAPE, credit
from experiments.E4_38_reread.routes import ARMS, cases, plans
from experiments.E4_38_reread.score import (FIELDS, SCORES, SUMMARY, evaluate, support)
from .bounds import address, equal, layout, summarize

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "docs/goal/E4_38"
PINS = {
    "experiments/E4_47_switch_bound/design.md":
        "d7b00df502dfb2db7692403028f4d58b0d8f6950320c2f69737395d4bf25c9aa",
    "docs/goal/E4_38/inputs/record.json":
        "d979629cb904061b5e61eb9d9738ec29bcaae06b0f9504c35cc1477893768a57",
    "docs/goal/E4_30/score/scores.jsonl": SCORES,
    "docs/goal/E4_30/score/summary.json": SUMMARY,
}
SPACE = 2 * 2**30
DISK = 32 * 2**20
CPU = 300
CHANNELS = int(np.prod(SHAPE[1:])) * 16


def pinned(path, pin):
    b = path.read_bytes()
    check(digest(b) == pin, "hash mismatch " + path.name)
    return b


def lines(body):
    return list(map(json.loads, body.splitlines()))


def package(folder, pin, names):
    record = json.loads(pinned(folder / "record.json", pin))
    check(record["exit"] == 0 and record["stage"] == "E4_38_reread"
          and set(record["files"]) == set(names), "source record")
    return {k: pinned(folder / k, value) for k, value in record["files"].items()}


def manifest():
    blobs = {name: pinned(ROOT / name, pin) for name, pin in PINS.items()}
    files = package(BASE / "inputs", PINS["docs/goal/E4_38/inputs/record.json"],
                    ("requests.jsonl", "cost.jsonl", "seal.json"))
    seal = json.loads(files["seal.json"])
    check(seal["requests"] == digest(files["requests.jsonl"]) and
          seal["details"] == digest(files["cost.jsonl"]) and seal["requests_n"] == 48,
          "E4.38 input seal")
    ops, addresses = {}, {}
    for key, row, cost in zip(cases(), lines(files["requests.jsonl"]),
                              lines(files["cost.jsonl"]), strict=True):
        check(all(tuple(source[k] for k in FIELDS[:3]) == key for source in (row, cost)),
              "address order")
        addresses[key] = address(row["cells"]["indexed"])
        for op, old in zip(plans(row), cost["operators"], strict=True):
            check(all(old[k] == v for k, v in op.items() if k != "pairs")
                  and old["targets"] == len(op["pairs"]), "address ledger")
            ops[(*key, op["arm"])] = op
    original = [r for r in lines(blobs["docs/goal/E4_30/score/scores.jsonl"])
                if r["stage"] == "natural"]
    native = {tuple(r[k] for k in FIELDS): r for r in original}
    check(len(native) == len(original) == 192 and len(ops) == 192, "source census")
    return ops, addresses, native, seal["requests"]


def audit_rows(rows, ops, native):
    records = {}
    for r in rows:
        key = tuple(r[k] for k in FIELDS)
        seed, world, side, n = key
        arm = r["arm"]
        check(type(seed) is type(n) is int and n in (0, 1) and arm in ARMS
              and key in native and (*key, arm) not in records, "request key")
        op = ops[seed, world, side, arm]
        check(r["operator"] == op["operator"] and r["support"] == support(op["pairs"])
              and r["alias"] == op["alias"], "operator mismatch")
        bit = native[key]["bit"]
        check(bit == int(world != "O") == r["bit"] and r["pixels"] == native[key]["pixels"],
              "template identity")
        for field in ("mse_off", "mse_on", "mse", "future_mse", "protected_mse", "local_mse",
                      "first", "accuracy", "error"):
            check(0 <= r[field] <= 1, "invalid fraction " + field)
        equal(r["p"], r["mse_off"] - r["mse_on"], "signed contrast")
        equal(r["local_mse"], r["mse_on" if bit else "mse_off"], "local MSE")
        check(r["accuracy"] == credit(r["p"] * (2 * bit - 1))
              and r["error"] == 1 - r["accuracy"] and r["native_accuracy"] == native[key]["accuracy"]
              and r["direction"] == ("off", "tie", "on")[int(np.sign(r["p"])) + 1],
              "rating mismatch")
        area = r["pixels"] * 3
        check(area == r["local_channels"] and r["protected_channels"] == CHANNELS - area,
              "pixel accounting")
        equal((area * r["local_mse"] + (CHANNELS-area) * r["protected_mse"]) / CHANNELS,
              r["future_mse"], "loss reconstruction")
        if arm == "native":
            check(all(v == r[k] for k, v in native[key].items() if k != "stage"), "E4.30 drift")
        records[(*key, arm)] = r
    check(set(records) == {(*k, n, a) for k, n, a in product(cases(), (0, 1), ARMS)},
          "48 x 8 scoring census")
    for key, r in records.items():
        if r["alias"] is not None:
            source = records[(*key[:-1], r["alias"])]
            check(source["alias"] is None and all(source[k] == r[k] for k in
                  ("rgb", "operator", "local_mse", "protected_mse", "p", "future_mse")),
                  "alias identity")
        equal(r["native_minus_arm"], records[(*key[:-1], "native")]["local_mse"] -
              r["local_mse"], "native contrast")
        equal(r["arm_minus_indexed"], r["local_mse"] -
              records[(*key[:-1], "indexed")]["local_mse"], "index contrast")
    return records


def compare(actual, other):
    if isinstance(actual, dict):
        check(actual.keys() == other.keys(), "result fields")
        for k, v in actual.items():
            compare(v, other[k])
    elif isinstance(actual, (tuple, list)):
        for a, b in zip(actual, other, strict=True):
            compare(a, b)
    elif isinstance(actual, float):
        equal(actual, other, "replayed statistic")
    else:
        check(actual == other, "replayed discrete field")


def source(pin):
    ops, addresses, native, routes = manifest()
    files = package(BASE / "score", pin,
                    ("scores.jsonl", "summary.json", "roundtrip.jsonl", "pairs.jsonl"))
    rows = lines(files["scores.jsonl"])
    records = audit_rows(rows, ops, native)
    summary = json.loads(files["summary.json"])
    check(summary["routes_pin"] == routes and summary["previous_scores"] == SCORES and
          summary["previous_summary"] == SUMMARY and summary["executed_actions"] == 0 and
          summary["generated_camera_progress"] == "unresolved", "scoring lineage")
    measured, pairs = evaluate(rows, lines(files["roundtrip.jsonl"]))
    compare(measured, {k: summary[k] for k in measured})
    compare(pairs, lines(files["pairs.jsonl"]))
    return records, addresses, measured


def analyze(pin):
    records, addresses, measured = source(pin)
    layouts = []
    for seed in SEEDS:
        keys = list(cases([seed]))
        def tensor(field):
            return np.array([[[records[(*key, n, a)][field] for a in ARMS] for n in (0, 1)]
                             for key in keys], dtype=np.float64)
        available = [records[(*key, 0, "indexed")]["support"]["targets"] > 0 for key in keys]
        row = layout(tensor("local_mse"), tensor("protected_mse"), tensor("p"), available,
                     [addresses[key] for key in keys])
        layouts.append(dict(seed=seed, histories=[list(k) for k in keys], **row))
    both = [r for r in layouts if all(r["support"])]
    check([r["seed"] for r in both] == [41501, 41504, 41505, 41509, 41510, 41512],
          "support stratum")
    all_rows = summarize(layouts, SEEDS)
    restricted = summarize(both, [r["seed"] for r in both])
    restricted.pop("necessary_gates")
    binary = measured["posthoc_native_indexed_only"]
    for key, name in (("best_fixed_mse", "F2_loss"), ("oracle_mse", "Q_loss"),
                      ("headroom", "F2_minus_Q")):
        equal(binary[key], all_rows["stats"][name]["mean"], "prior binary oracle")
    for arm in ARMS:
        prior = measured["arms"][arm]
        for field, name in (("loss", "local_mse"), ("protected", "protected_mse"), ("rank", "rank")):
            equal(prior[name][0], all_rows["stats"][arm + "_" + field]["mean"], "arm means")
    return layouts, dict(full=all_rows, double_support=restricted, score_record=pin, sources=PINS,
                         arms=ARMS, history_order=["O", "same-side wall"], noise_order=[0, 1],
                         model_calls=0, executed_actions=0, generated_camera_progress="unresolved")


def main():
    if len(sys.argv) == 2:
        path = Path(sys.argv[1])
        saved = json.loads((path / "summary.json").read_bytes())
        raw = pinned(path / "layouts.jsonl", saved["layouts_sha256"])
        rows, result = analyze(saved["score_record"])
        compare(rows, lines(raw))
        compare(result, {k: saved[k] for k in result})
        print(result["full"]["necessary_gates"])
        return
    start = time.monotonic()
    path = Path(os.environ["E4_OUT"])
    check(not any(path.iterdir()) and len(sys.argv) == 1 and
          0 < int((path.parent / "timeout").read_text()) <= CPU and
          os.environ["CUDA_VISIBLE_DEVICES"] == "" and
          len(list(Path("/proc/self/task").iterdir())) == 1, "single-thread bounded run")
    soft, hard = resource.getrlimit(resource.RLIMIT_AS)
    if soft == resource.RLIM_INFINITY or soft > SPACE:
        resource.setrlimit(resource.RLIMIT_AS, (SPACE, hard))
    rows, result = analyze(os.environ["E438_SCORE_RECORD"])
    payload = "".join(json.dumps(row, allow_nan=False) + "\n" for row in rows).encode()
    result.update(layouts_sha256=digest(payload), seconds=time.monotonic()-start,
                  peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                  numpy=np.__version__)
    check(result["seconds"] < CPU and result["peak_kib"] * 1024 < SPACE and
          len(payload) + len(json.dumps(result, indent=2, allow_nan=False).encode()) + 1 < DISK,
          "time, memory or disk")
    write(path, "layouts.jsonl", rows)
    write(path, "summary.json", result)
    pinned(path / "layouts.jsonl", result["layouts_sha256"])
    print(result["full"]["necessary_gates"])


if __name__ == "__main__":
    main()

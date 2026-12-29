"""Aggregate held UE calls without disclosing clip, scene or path identifiers."""
from pathlib import Path
import csv
import hashlib
import json
import sys


def recount(folder, target):
    raw = folder/"ue_private.csv"
    receipt = (folder/"evaluation.json").read_bytes()
    assert hashlib.sha256(receipt).hexdigest() == "b49f5379973649ce6555942f1cae38eca6c8281e9060c6f67f726f45a037bbc3"
    assert hashlib.sha256(raw.read_bytes()).hexdigest() == json.loads(receipt)["files"][raw.name]
    with raw.open(newline="") as stream:
        records = list(csv.DictReader(stream))
    assert len(records) == 17*224
    long_a = [r for r in records if r["family"] == "A" and float(r["end_m"]) == .92]
    rows = []
    for level in ("all", "1", "2", "3", "4"):
        subset = [r for r in long_a if level == "all" or r["map"] == level]
        lookup = {(r["method"], r["path"]): r for r in subset}
        for name in sorted({r["method"] for r in subset}):
            cases = [r for r in subset if r["method"] == name]
            n = 48 if level == "all" else 12
            assert len(cases) == n*2 and len(lookup) == 17*n*2
            hi = [float(r["risk"]) for r in cases if r["body"] == "1"]
            lo = [float(r["risk"]) for r in cases if r["body"] == "0"]
            assert len(hi) == len(lo) == n
            differences = 0
            for r in cases:
                matched = lookup["b33_align", r["path"]]
                assert r["body"] == matched["body"]
                differences += r["call"] != matched["call"]
            rows.append(dict(map=level, method=name, danger=n, free=n, min_danger=min(hi),
                             max_free=max(lo), different_calls_from_align=differences))
    with target.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions must be enabled")
    recount(Path(sys.argv[1]), Path(sys.argv[2]))

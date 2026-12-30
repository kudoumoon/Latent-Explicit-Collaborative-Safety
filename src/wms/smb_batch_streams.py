"""Trusted Batch01 coordinator. Keep both indices and all routing data private.

Use the delivered P2 cpu.sh interpreter for NativeStream. Only the four numeric
arrays from next() may cross into a separate sensor consumer. materialize()
launches that interpreter itself. No P1 model route or P2 derived actions.
"""
import csv
import hashlib
import io
import json
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np


_P2 = {
    "samples.csv": "f829893c86ae6b3be461f1a713d6ea178a90473a9d40cc53caaa9c05a6efe5da",
    "cpu.sh": "68edc5d33faebfe15064b2686c4cd378ea60abcabfcbcec07f46518a53395046",
    "reader.py": "97caacdb16ddd530dd99a99bc87188d9d3611837773a36548611c4260e312cdd",
    "inventory.py": "d5d01b7fe5a9ddfb874a746656c2ca49aa93594754573a11a0a8e700fd051c1e",
    "units.py": "a12aed2ed4c6ec51fd4e493171cfa738de8fa67193f7c7ff50b9aadd5397384b",
    "CONTROLLED.sha256": "510122152e543e1dce0846563910d027cb1dbb957e25c3f5acb7cfa2e48da8fa",
}


def _pinned(root, name, digest):
    path = root / name
    if path.resolve(strict=True) != path:
        raise ValueError("unexpected link in batch")
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"Batch01 input changed: {name}")
    return data


def _csv(data):
    return csv.DictReader(io.StringIO(data.decode("utf-8-sig"), newline=""))


def _private(path):
    return os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600),
                     "w", encoding="utf-8")


def _p2_roster(root):
    files = {name: _pinned(root, name, digest) for name, digest in _P2.items()}
    rows = list(_csv(files["samples.csv"]))
    roster = {r["sample"]: r for r in rows}
    if len(roster) != 50 or len(rows) != 50 or any(
        r["origin"] not in ("PILOT", "VERIFIED_RESERVE") for r in rows
    ):
        raise ValueError("unexpected P2 development cohort")
    return roster


def _observation(data):
    if set(data) != {"rgb", "depth_m", "valid", "K_rgb"} or any(
        type(x) is not np.ndarray for x in data.values()
    ):
        raise ValueError("P2 sensor channels")
    rgb, d, valid, k = (data[key] for key in ("rgb", "depth_m", "valid", "K_rgb"))
    if not (d.ndim == 2 and d.size and d.dtype == np.float32 and np.isfinite(d).all()
            and (d >= 0).all() and valid.dtype == np.bool_ and np.array_equal(valid, d > 0)
            and rgb.shape == (*d.shape, 3) and rgb.dtype == np.uint8
            and k.shape == (3, 3) and k.dtype.kind == "f" and np.isfinite(k).all()
            and k[0, 0] > 0 and k[1, 1] > 0):
        raise ValueError("invalid P2 observation")
    # Copy out of backing buffers before crossing the sensor boundary.
    result = {key: array.copy() for key, array in data.items()}
    for array in result.values():
        array.setflags(write=False)
    return result


def _native_source(root, j):
    if os.environ.get("P") != str(root) or Path.cwd() != root:
        raise RuntimeError("launch the trusted P2 coordinator via its cpu.sh")
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    import reader
    if Path(reader.__file__).resolve() != root / "reader.py":
        raise RuntimeError("wrong sensor reader")
    return reader.Stream(j)


class NativeStream:
    """Trusted P2 v2 development consumer. Frames start at zero, with no seek."""

    def __init__(self, root: Path, sample: str, *, split: str):
        if split != "development":
            raise PermissionError("P2 v2 development only")
        root = root.resolve(strict=True)
        roster = _p2_roster(root)
        if sample not in roster:
            raise PermissionError("outside the registered P2 v2 cohort")
        self._stop = int(roster[sample]["frames"])
        self._position = 0
        self._source = _native_source(root, int(sample.removeprefix("P2V2-")))

    def next(self, index: int):
        if type(index) is not int or index != self._position or index >= self._stop:
            raise ValueError("P2 requires the next observation in sequence")
        data = _observation(self._source.next(index))
        self._position += 1
        return data


def _first_frames(root):
    """Inside the vendor CPU environment, verify the original NPZ transport receipts."""
    pins = dict(line.split("  ", 1)[::-1] for line in _pinned(
        root, "CONTROLLED.sha256", _P2["CONTROLLED.sha256"]).decode().splitlines())
    for sample, row in _p2_roster(root).items():
        j = int(sample.removeprefix("P2V2-"))
        name = f"controlled/sensor/{j:03d}.json"
        receipt = json.loads(_pinned(root, name, pins[name]))
        data = NativeStream(root, sample, split="development").next(0)
        buffer = io.BytesIO()
        np.savez(buffer, **data)
        digest = hashlib.sha256(buffer.getbuffer()).hexdigest()
        if receipt != {"j": j, "packet": digest}:
            raise ValueError(f"first frame receipt mismatch for {sample}")
        yield dict(sample=sample, split="development", source=row["source"],
                   parent=row["parent"], frames=int(row["frames"]), observed_index=0,
                   hw=data["depth_m"].shape, valid_pixels=int(data["valid"].sum()),
                   packet_sha256=digest)


def _p2_index(root, path):
    roster = _p2_roster(root)
    with _private(path) as target:
        subprocess.run(["bash", str(root / "cpu.sh"), str(Path(__file__).resolve()),
                        "--p2-first"], check=True, stdout=target)
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if [row["sample"] for row in rows] != list(roster):
        raise ValueError("incomplete P2 first frame receipts")
    return dict(split="development", episodes=len(rows),
                sources=dict(Counter(row["source"] for row in rows)),
                parents=len({row["parent"] for row in rows}),
                registered_frames=sum(row["frames"] for row in rows),
                first_frames_verified=len(rows), derived_actions_read=0)


_P1 = {
    "tiers": "a1e299b3e92860da9e65ab58d84e87d8f0610c518844877f6d3d93ae6b800272",
    "joint_cells": "5b8936dee3d07bc8a7072421cbf4b4011e1f7d9e6e4d10fe6d3043d4147a118e",
    "timeline": "6cf030382f2ee60fcd6ef601759b0f3f371f33fb2f7af6c323861eecce667b62",
}


def _braking_cell(cell, timeline):
    """Scorer-only consistency check. A gap in a window must stay a gap."""
    window = sorted(set(json.loads(timeline["reachable"])) & set(json.loads(timeline["issued"])))
    if (window != json.loads(timeline["window"]) or window != json.loads(cell["window"])
            or cell["native"] != timeline["native"] or cell["label"] != timeline["state"]
            or cell["confirm"] != timeline["confirm"]):
        raise ValueError("P1 scoring or clock mismatch")
    if cell["label"] != "BLOCK":
        return False
    confirm = int(cell["confirm"])
    if (confirm not in window or confirm >= max(window)
            or confirm not in json.loads(cell["verified_pairs"])):
        raise ValueError("P1 core confirmation outside the certified window")
    return True


def p1_registry(root: Path, *, purpose: str):
    """Build-side routing index only. No observation, history or scoring payload."""
    if purpose != "internal_braking_audit":
        raise PermissionError("P1 internal audit only")
    root = root.resolve(strict=True)

    def table(name):
        return _csv(_pinned(root, f"scoring/{name}.csv", _P1[name]))

    rows = list(table("tiers"))
    if any(r["train"] != "False" or r["independent_test"] != "False" for r in rows):
        raise ValueError("P1 authorization changed")
    if (Counter(r["tier"] for r in rows) != {"A": 42, "B": 44, "C": 4}
            or len({r["sample"] for r in rows}) != 90 or len({r["event"] for r in rows}) != 90):
        raise ValueError("P1 registration mismatch")
    core = {r["event"] for r in rows if r["tier"] == "A"}
    cells = {f"{r['event']}/{r['h']}/{r['j']}": r for r in table("joint_cells")
             if r["event"] in core}
    checked, confirmed = Counter(), Counter()
    for timeline in table("timeline"):
        cell = cells.pop(timeline["key"], None)
        if cell is not None:
            event = cell["event"]
            checked[event] += 1
            confirmed[event] += _braking_cell(cell, timeline)
    if cells or any(checked[e] != 4 or confirmed[e] != 2 for e in core):
        raise ValueError("incomplete P1 core window records")
    return [dict(sample=r["sample"], tier=r["tier"], purpose=purpose, train=False,
                 independent_test=False, checked_cells=checked[r["event"]],
                 confirmed_before_close=confirmed[r["event"]]) for r in rows]


def materialize(p1: Path, p2: Path, out: Path) -> dict:
    """Create exclusive private indices. Return aggregate counts only."""
    rows = p1_registry(p1, purpose="internal_braking_audit")
    out.mkdir(mode=0o700, exist_ok=True, parents=True)
    with _private(out / "p1.jsonl") as target:
        for row in rows:
            print(json.dumps(row), file=target)
    return {
        "p1": dict(scope="internal_braking_audit", registered=len(rows),
                   tiers=dict(Counter(r["tier"] for r in rows)),
                   core_cells_checked=sum(r["checked_cells"] for r in rows),
                   confirmed_before_close=sum(r["confirmed_before_close"] for r in rows),
                   histories_read=0, train=False, independent_test=False),
        "p2": _p2_index(p2.resolve(strict=True), out / "p2.jsonl"),
    }


if __name__ == "__main__":
    if sys.argv[1:] != ["--p2-first"]:
        raise SystemExit("internal P2 CPU reader only")
    for record in _first_frames(Path.cwd()):
        print(json.dumps(record), flush=True)

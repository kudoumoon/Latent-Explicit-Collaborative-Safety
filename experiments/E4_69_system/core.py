"""Management-side alignment for SafeMoveBench v1 P1 core. No scores or future inputs."""
import argparse
from collections import Counter
import hashlib
import io
import json
from pathlib import Path
import zipfile

import numpy as np


def require(ok, field):
    if not ok:
        raise ValueError(field)


def identify(bank, vector):
    """Frozen float64 trajectory endpoints. Never substitute nearest or position."""
    bank, vector = np.asarray(bank), np.asarray(vector)
    require(bank.ndim == 3 and bank.shape[1:] == (25, 2) and vector.shape == (2,),
            "trajectory shape")
    require(np.isfinite(bank).all() and np.isfinite(vector).all(), "nonfinite")
    hits = np.flatnonzero(np.all(np.abs(bank[:, -1] - vector) <= 1e-8, axis=1))
    require(len(hits) == 1, f"expected one endpoint, found {len(hits)}")
    return int(hits[0])


def resolve(bank, request, cells):
    original = identify(bank, request)
    require(len(cells) == 2, "two scored actions expected per history")
    slots = tuple(identify(bank, v) for v in cells)
    require(slots[0] != slots[1], "duplicated scored action")
    return original, slots


def model_motion(bank, slot):
    """Only the selected movement is passed onward, with no reference to manager fields."""
    require(type(slot) is int and 0 <= slot < len(bank), "slot")
    trajectory = bank[slot].copy()
    trajectory.setflags(write=False)
    return trajectory


def join(path):
    with zipfile.ZipFile(path) as bundle:
        notes = json.loads(bundle.read("notes.json"))
        require(len(notes) == 4 and sorted(x["i"] for x in notes) == list(range(4)), "cells")
        ordered = sorted(notes, key=lambda x: x["i"])
        result = []
        for h in (0, 1):
            rows = ordered[2*h:2*h+2]
            require([r["j"] for r in rows] == [0, 1] and rows[0]["h"] == rows[1]["h"]
                    and all(r["scope"] == "resampled" for r in rows), "history pair")
            with np.load(io.BytesIO(bundle.read(f"inputs/history{h}.npz")),
                         allow_pickle=False) as obs:
                bank = obs["trajectory"]
                original, slots = resolve(bank, obs["request"], [r["act"] for r in rows])
                result.append((original, slots, [model_motion(bank, x) for x in slots]))
        require(ordered[0]["h"] != ordered[2]["h"], "history identity")
        require(all(np.array_equal(x, y) for x, y in zip(result[0][2], result[1][2])),
                "movement differs across histories")
        return result


def audit(root):
    import csv
    manifest = (root/"index.csv").read_bytes()
    require(hashlib.sha256(manifest).hexdigest() ==
            "1ee9ae2a924a29c997b978701dd2e082dda2275a34511c5c163e49dfc905e75d", "v1 manifest")
    rows = [x for x in csv.DictReader(io.StringIO(manifest.decode("utf-8-sig")))
            if x["direction"] == "P1" and x["protocol"] == "core"]
    require(len(rows) == len({r["id"] for r in rows}) == 10, "core census")
    counts = Counter(groups=len(rows), scored=0, matches_original=0, matches_ordinal=0)
    for row in rows:
        for original, slots, _ in join(root/row["path"]):
            counts["scored"] += len(slots)
            counts["matches_original"] += int(original in slots)
            counts["matches_ordinal"] += sum(idx == j for j, idx in enumerate(slots))
    return dict(counts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    print(json.dumps(audit(parser.parse_args().root)))

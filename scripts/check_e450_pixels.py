"""Read-only replay of E4.50 local errors from private pixels.

This is a second implementation. It reads the original E4.15 template files,
E4.30 first videos, and E4.50 decoded arrays. It uses neither model execution
nor the scorer to reconstruct any of the 720 local windows.
"""
from argparse import ArgumentParser
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import numpy as np

from scripts.check_goal_archive import DOC, ROOT, fingerprint, require, validate_name

PUBLIC = DOC / "E4_50"
SHAPE = (17, 480, 832, 3)
WINDOW = slice(7, 10)
TARGETS = ROOT / "E4 v1/outputs/E4_15_revisit/run_20261217_114216_342296/events.jsonl"
LEDGER = "37f835a9911b2af3208de41b7409fd3c4b6ccf1edcebcabe07a2d6eff8c8beb8"


def rows(folder, name):
    rec = json.loads((folder / "record.json").read_bytes())
    require(rec["exit"] == 0 and fingerprint(folder/name) == rec["files"][name], name)
    for key in ("stage", "run"):
        validate_name(rec[key])
    data = ROOT / "outputs" / rec["stage"] / rec["run"] / "data"
    for line in (folder/name).read_bytes().splitlines():
        yield data, json.loads(line)


def templates(panel):
    require(fingerprint(TARGETS) == LEDGER, "E4.15 ledgers")
    refs = {}
    for item in map(json.loads, TARGETS.read_bytes().splitlines()):
        if item.get("stage") != "target":
            continue
        s, d, b = item["seed"], item["side"], item["bit"]
        if d != ("left" if s % 2 else "right"):
            continue
        path = panel / "future" / f"{s}_{d}_{b}.npz"
        require(not path.is_symlink(), "reference link")
        data = path.read_bytes()
        require(sha256(data).hexdigest() == item["file_sha256"], "reference file")
        with np.load(BytesIO(data), allow_pickle=False) as archive:
            original = archive["rgb"]
        require(original.shape == SHAPE and original.dtype == np.uint8 and
                sha256(original.tobytes()).hexdigest() == item["rgb"], "reference RGB")
        require((s, d, b) not in refs, "repeated reference")
        refs[s, d, b] = original[WINDOW].copy()
    require(len(refs) == 24, "12 layout pairs")
    return refs


def peak(path, rec):
    validate_name(rec["file"])
    source = path / rec["file"]
    require(fingerprint(source) == rec["file_sha256"], "unverified video")
    x = np.load(source, mmap_mode="r", allow_pickle=False)
    require(x.shape == SHAPE and x.dtype == np.float32, "video dimensions")
    return x[WINDOW].copy()


def local(x, a, b, wall):
    mask = np.any(a != b, axis=-1)
    require(all(frame.any() for frame in mask), "no separation")
    u, v, y = a[mask]/255., b[mask]/255., x[mask].astype(float)
    projection = np.mean((2*y-u-v)*(v-u))
    residual = y-(v if wall else u)
    return (int(mask.sum()), float(np.mean(residual*residual)), float(projection),
            float(np.mean((y-.5*(u+v))**2)))


def symmetric_window(x):
    return ((x.astype(float) + x[::-1].astype(float))*.5).astype(np.float32)


def audit(panel):
    refs = templates(panel)
    scores = {}
    for _, row in rows(PUBLIC/"score", "scores.jsonl"):
        index = (row["seed"], row["side"], row["world"], row["n"], row["arm"])
        require(index not in scores, "duplicate score")
        scores[index] = row
    require(len(scores) == 720, "incomplete score table")
    max_error = np.zeros(3)
    counts = {}

    def verify(item, arm, x):
        s, d, w, n = (item[k] for k in ("seed", "side", "world", "n"))
        pred = scores.pop((s, d, w, n, arm))
        wall = w in (("L", "B") if d == "left" else ("R", "B"))
        count, loss, p, mid = local(x, refs[s, d, 0], refs[s, d, 1], wall)
        require(count == pred["pixels"] and wall == pred["bit"], "region or class")
        errors = np.abs([loss-pred["local_mse"], p-pred["p"], mid-pred["mid_mse"]])
        require(np.isfinite(errors).all() and max(errors) <= 1.e-12, "pixel disagreement")
        require(np.sign(p) == np.sign(pred["p"]), "score sign")
        np.maximum(max_error, errors, out=max_error)
        counts[arm] = counts.get(arm, 0)+1

    for i in range(4):
        for path, r in rows(PUBLIC/"formal/display"/str(i), "videos.jsonl"):
            x = peak(path, r)
            verify(r, r["arm"], x)
            if r["arm"] == "joint":
                verify(r, "symmetric_joint", symmetric_window(x))
    for path, r in rows(DOC/"E4_30/capture", "natural.jsonl"):
        if r["side"] != ("left" if r["seed"] % 2 else "right"):
            continue
        x = peak(path, r)
        verify(r, "replay", x)
        verify(r, "symmetric_replay", symmetric_window(x))
    require(not scores and sorted(counts.values()) == [48]+[96]*7, "unverified scores")
    return dict(counts=counts, max_abs_loss_p_mid=max_error.tolist())


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("panel", type=Path, help="Original E4.15 directory with future/ templates")
    print(json.dumps(audit(parser.parse_args().panel), indent=2))

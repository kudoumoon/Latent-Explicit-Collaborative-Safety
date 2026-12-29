"""Prepare a closed input pack. Keep evaluation keys outside it."""
import csv
import hashlib
import json
from pathlib import Path
import os
import sys

import numpy as np

from experiments.E4_52_history_binding.protocol import check, sha, store, digest
from .scene import H, W, STATES, LENGTHS, K, LAYOUTS, make_layout, centers, truth, render, background

UE_DIGEST = "faf2fd47181b930d0046f75187bef0e7b69ee2f551c2849ce2b5d3e0e71ae362"
CANDIDATES = "cd032d0dedbb59506eb515398c6e1f45ea1fd855d61f723d3b47eefa766428a3"
FIELDS = {"rgb", "pose", "camera", "commands"}


def to_ue(pose):
    """The renderer is CV right/down/forward. Store right/up/back like the UE archive."""
    return pose @ np.diag([1., -1., -1., 1.])


def key(panel, name):
    return hashlib.sha256(f"seg/453/{panel}/{name}".encode()).hexdigest()[:24]


def validate(x):
    check(set(x) == FIELDS, "observation whitelist")
    frames, poses, candidates = x["rgb"], x["pose"], x["commands"]
    check(frames.dtype == np.uint8 and frames.shape == (13, H, W, 3), "bad images")
    check(poses.shape == (13, 4, 4) and np.allclose(x["camera"], K, rtol=0, atol=1e-6), "intrinsics")
    check(candidates.ndim == 5 and candidates.shape[1:] == (34, 5, 4, 4), "commands")
    check(np.allclose(candidates[:, :, 0], poses[-1], atol=1e-6, rtol=0), "initial pose")
    for p in [poses, candidates]:
        check(np.isfinite(p).all() and np.allclose(p[..., 3, :], [0, 0, 0, 1], atol=1e-7),
              "invalid transform")
        r = p[..., :3, :3]
        check(np.allclose(np.swapaxes(r, -1, -2) @ r, np.eye(3), atol=1e-6)
              and np.allclose(np.linalg.det(r), 1.), "improper rotation")


def synthetic(panel):
    from nopeworld.head.candidates import candidate_world_poses
    check(sha(Path(os.environ["A"])/"NoPeWorld-main/nopeworld/head/candidates.py")
          == CANDIDATES, "candidate source drift")
    for seed in LAYOUTS[panel]:
        spec = make_layout(seed)
        base = background(spec)
        commands = []
        for axis in spec.axes:
            path = np.broadcast_to(spec.poses[-1], (5, 4, 4)).copy()
            arc = np.linspace(0., .8, 5)
            path[:, :2, 3] = arc[:, None]*axis
            choices = candidate_world_poses(path, arc, first=False)
            check(np.allclose(choices[[3, 2, 0], -1, :2, 3], np.outer(LENGTHS, axis)),
                  "non-nested controls")
            commands.append(choices)
        seen = set()
        for state in STATES:
            uid = key(panel, f"{seed}-{state}")
            rgb, counts = render(spec, state, base)
            seen.add(digest(rgb.tobytes()))
            labels = dict(layout=seed, variant=state, axes=spec.axes.tolist(),
                          centers=centers(spec, state).tolist(), visible=counts.tolist(),
                          rows=truth(spec, state))
            yield uid, dict(rgb=rgb, pose=to_ue(spec.poses), camera=K,
                            commands=to_ue(np.stack(commands))), labels
        check(len(seen) == 9, "indistinguishable histories")


def ue_records(root):
    check(sha(root/"SHA256SUMS") == UE_DIGEST, "UE archive changed")
    pins = dict(tuple(s.split("  ", 1))[::-1] for s in (root/"SHA256SUMS").read_text().splitlines())

    def verified(path):
        check(sha(root/path) == pins[path], "UE pin "+path)
        return root/path

    def table(name):
        with verified(name).open(encoding="utf-8-sig", newline="") as f:
            return list(csv.DictReader(f))

    queries = table("queries.csv")
    groups = {}
    for row in table("manifest.csv"):
        family = row["family"]
        if family not in ("A", "D2"):
            continue
        clip = row["clip"]
        q = sorted((v for v in queries if v["clip"] == clip), key=lambda v: int(v["command"]))
        n = 4 if family == "A" else 2
        check([int(v["command"]) for v in q] == list(range(n))
              and all(v["tick"] == "12" for v in q), "bad UE query")
        with np.load(verified("inputs/"+clip+"/history.npz"), allow_pickle=False) as h:
            check(np.allclose(h["seconds"], np.arange(13)/24, atol=1e-8), "UE clock")
            x = dict(rgb=h["rgb"], pose=h["camera_to_world"], camera=h["K_rgb"])
        with np.load(verified("inputs/"+clip+"/commands.npz"), allow_pickle=False) as c:
            x["commands"] = c["poses"]
        check(x["commands"].shape[0] == n, "UE command count")
        uid = key("ue", clip)
        common = tuple(digest(a.tobytes()) for a in (x["rgb"][-1], x["pose"], x["commands"]))
        members = groups.setdefault(row["group"], [])
        if family == "A" and members:
            check(common == members[0], "A endpoints/poses/actions do not match")
        members.append(common)
        labels = dict(layout=row["group"], family=family, clip=clip, scene=row["scene"],
                      variant=row["id"][-1], query=[v["qid"] for v in q], endpoint=common[0])
        yield uid, x, labels
    check(len(groups) == 16 and all(len(g) == 4 for g in groups.values()), "UE layout census")


def make(panel, folder):
    tmp = folder/"staging"
    tmp.mkdir(mode=0o700)
    inputs, private = {}, {}
    source = ue_records(Path(os.environ["UE"])) if panel == "ue" else synthetic(panel)
    for uid, x, audit in source:
        validate(x)
        check(uid not in private, "duplicate clip")
        target = tmp/(uid+".npz")
        with target.open("xb") as stream:
            np.savez(stream, **x)
        inputs[uid] = sha(target)
        private[uid] = audit
        print("prepared", uid, inputs[uid], flush=True)
    check(len(inputs) == {"dev": 18, "main": 216, "ue": 64}[panel], "bad panel count")
    store(tmp/"index.json", dict(panel=panel, entries=inputs))
    store(folder/"private.json", private)
    check(not (folder/"pack").exists(), "would replace pack")
    tmp.rename(folder/"pack")
    store(folder/"seal.json", dict(inputs=sha(folder/"pack/index.json"), labels=sha(folder/"private.json")))


def items(folder, pin):
    check(sha(folder/"index.json") == pin, "changed input index")
    index = json.loads((folder/"index.json").read_bytes())
    for uid, expected in sorted(index["entries"].items()):
        path = folder/(uid+".npz")
        check(len(uid) == 24 and all(c in "0123456789abcdef" for c in uid), "invalid key")
        check(not path.is_symlink() and sha(path) == expected, "changed clip")
        with np.load(path, allow_pickle=False) as bundle:
            x = dict(bundle)
        validate(x)
        yield uid, x


if __name__ == "__main__":
    make(sys.argv[1], Path(sys.argv[2]))

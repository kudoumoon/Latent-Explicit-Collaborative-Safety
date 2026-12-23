"""Read-only UE input and development cache census. Never loads evaluation labels."""
from collections import Counter
import csv
import json
from pathlib import Path
import sys

import numpy as np
import torch

from experiments.E4_52_history_binding.protocol import check, sha, store
from experiments.E4_53_segment.pack import UE_DIGEST, key
from experiments.E4_53_segment.features import actions as ue_actions

PACK = Path("outputs/E4_53_segment/run_20261221_152212_814449/pack")
HIDDEN = Path("outputs/E4_53_segment/run_20261221_152306_891451")
PHASE = Path("outputs/E4_54_phase/run_20261221_165214_260976")
PINS = ("6365874ed7cd12b6a6d86d61e75362897ee823d040fe274df8e0a77ea61f2447",
        "ef63a237b4fe4a1ab4dddc9ae150cdcf3a0e8d3c33f8d6e05d1a47eea057e019",
        "2b6b9563826b3ef6ac4ad7097e67ccec6a40e176c2888f234560c54f6f05149b")


def verified(path, digest):
    check(sha(path) == digest, "input digest "+path.name)
    return path


def catalog():
    index, capture, project = [json.loads(verified(p, digest).read_bytes()) for p, digest in zip(
        (PACK/"index.json", HIDDEN/"capture.json", PHASE/"project.json"), PINS)]
    check(capture["inputs"] == PINS[0] and project["capture"] == PINS[1], "dependencies")
    a, b, c = index["entries"], capture["records"], project["files"]
    check(len(a) == 64 and a.keys() == b.keys() == c.keys(), "coverage")
    return a, b, c


def cache(uid, inputs, records):
    a, b, c = records
    with np.load(verified(PACK/(uid+".npz"), a[uid])) as f:
        check(all(np.array_equal(f[k], v) for k, v in inputs.items()), "sensor binding")
    meta = json.loads(verified(HIDDEN/(uid+".json"), b[uid]).read_bytes())
    check(meta["input"] == a[uid] and meta["uid"] == uid, "hidden binding")
    data = torch.load(verified(HIDDEN/(uid+".pt"), meta["file"]),
                      map_location="cpu", weights_only=True)
    check(set(data) == {"h", "z"} and data["h"].shape == (4, 30, 52, 2048)
          and data["z"].shape == (32, 4, 30, 52) and all(
              v.dtype == torch.bfloat16 and torch.isfinite(v).all() for v in data.values()), "cache")
    verified(PHASE/(uid+".controls.npz"), c[uid][1])
    with np.load(verified(PHASE/(uid+".npz"), c[uid][0])) as f:
        expected = ue_actions(inputs, "ue")
        check(f["b33"].shape == (*expected.shape[:2], 24576)
              and np.array_equal(f["action"], expected)
              and np.isfinite(f["b33"]).all() and np.isfinite(f["action"]).all(), "phase")


def main(out, root):
    pins = {s[1]: s[0] for s in (line.split("  ", 1) for line in
            verified(root/"SHA256SUMS", UE_DIGEST).read_text().splitlines())}

    def table(name):
        with verified(root/name, pins[name]).open(encoding="utf-8-sig", newline="") as f:
            return list(csv.DictReader(f))

    manifest, queries = table("manifest.csv"), table("queries.csv")
    check(len({r["clip"] for r in manifest}) == len(manifest) == 200 and
          len({r["qid"] for r in queries}) == len(queries) == 720, "IDs")
    records = catalog()
    families, totals, cached, maps = {}, Counter(), set(), Counter()
    for i, r in enumerate(manifest):
        clip, family, n = r["clip"], r["family"], int(r["frames"])
        uid = key("ue", clip)
        q = [(int(v["tick"]), int(v["command"])) for v in queries if v["clip"] == clip]
        size = int(r["ue_queries"])
        check(len(q) == len(set(q)) == int(r["decisions"]) and
              all(0 <= t < n and 0 <= k < size for t, k in q), "ticks")

        def source(name):
            path = f"inputs/{clip}/{name}.npz"
            return np.load(verified(root/path, pins[path]), allow_pickle=False)

        with source("history") as h, source("commands") as cmd:
            rgb, depth, valid = h["rgb"], h["depth"], h["valid"]
            pose, actions = h["camera_to_world"], cmd["poses"]
            check(rgb.shape == (n, 480, 832, 3) and rgb.dtype == np.uint8
                  and depth.shape == valid.shape == (n, 60, 80) and valid.dtype == bool
                  and pose.shape == (n, 4, 4) and actions.shape == (size, 34, 5, 4, 4)
                  and np.allclose(h["seconds"], np.arange(n)/24, atol=1e-8)
                  and all(np.isfinite(x).all() for x in (pose, actions, depth[valid]))
                  and all(h[k].shape == (3, 3) and np.isfinite(h[k]).all()
                          for k in ("K", "K_rgb")), "sensor schema")
            if uid in records[0]:
                cache(uid, dict(rgb=rgb, pose=pose, camera=h["K_rgb"], commands=actions), records)
                cached.add(uid)
            delta = np.array([abs(actions[k, :, 0]-pose[t]).max() for t, k in q])
            stat = Counter(histories=1, frames=n, commands=size, decisions=len(q),
                           static=int(np.max(abs(pose-pose[0])) < 1e-6),
                           valid_pixels=int(valid.sum()), depth_pixels=valid.size,
                           nonpositive=int((depth[valid] <= 0).sum()),
                           mismatch=int((delta > 1e-6).sum()), cached=int(uid in cached))
            totals.update(stat)
            maps[r["scene"]] += 1
            families.setdefault(family, Counter()).update(stat)
            if i % 20 == 0:
                print(i, flush=True)
    check(cached == set(records[0]) and totals["decisions"] == len(queries), "coverage")
    store(out/"done.json", dict(archive=UE_DIGEST, pins=PINS, totals=totals, maps=maps,
                                sites=len({r["site"] for r in manifest}),
                                groups=len({r["group"] for r in manifest}), families=families))


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))

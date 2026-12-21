"""Make a disjoint, fully blinded test panel. Keep the existing archive read-only."""
import csv
from pathlib import Path
import os
import shutil
import sys

import numpy as np

from experiments.E4_52_history_binding.protocol import check, sha, store, digest
from experiments.E4_53_segment.audit import read
from experiments.E4_53_segment.pack import CANDIDATES, key, to_ue, validate
from experiments.E4_53_segment.scene import (K, LAYOUTS, STATES, LENGTHS, background, centers,
                                           make_layout, render, truth)

FRESH = tuple(range(454101, 454125))
E53 = "1805f43f7561e51a8456fa1e8f03f5b34a34f81ee5657193396e73e21074ac42"


def original(path, tag):
    source = Path("docs/goal/E4_53/runs.csv")
    check(sha(source) == E53, "E4.53 inventory changed")
    with source.open() as stream:
        row, = [v for v in csv.DictReader(stream) if v["tag"] == tag]
    check(path.name == row["run"] and (path/"exit").read_text().strip() == row["exit"] == "0"
          and (path/"commit").read_text().strip() == row["commit"]
          and sha(path/row["evidence"]) == row["sha256"], "changed predecessor " + tag)
    return row["sha256"]


def sealed(source, panel):
    original(source, "s53a"+panel)
    pins = read(source/"seal.json")
    check(sha(source/"pack/index.json") == pins["inputs"], "input inventory")
    index = read(source/"pack/index.json")
    check(index["panel"] == panel, "wrong archive")
    return index["entries"]


def canary(out, source):
    entries = sealed(source, "dev")
    uid = min(entries)
    filename = uid+".npz"
    pack = out/"pack"
    pack.mkdir()
    with (source/"pack"/filename).open("rb") as src, (pack/filename).open("xb") as f:
        shutil.copyfileobj(src, f)
    check(sha(pack/filename) == entries[uid], "bad engineering copy")
    store(pack/"index.json", dict(panel="dev", entries={uid: entries[uid]}))
    store(out/"seal.json", dict(inputs=sha(pack/"index.json"), old=uid))


def compare(out, source, capture):
    original(source, "s53bdev")
    check((capture/"exit").read_text().strip() == "0", "canary failed")
    before = read(source/"capture.json")["records"]
    after = read(capture/"capture.json")["records"]
    uid = min(before)
    check(list(after) == [uid], "different engineering example")
    records = []
    for folder, pins in ((source, before), (capture, after)):
        path = folder/(uid+".json")
        check(sha(path) == pins[uid], "unsealed example")
        row = read(path)
        check(sha(folder/(uid+".pt")) == row["file"] and row["repeat"], "tensor drift")
        records.append(row)
    a, b = records
    matches = {k: a[k] == b[k] for k in ("input", "hidden", "vae", "selected", "scores")}
    store(out/"compare.json", dict(uid=uid, matches=matches, source=sha(source/"capture.json"),
                                   new=sha(capture/"capture.json")))
    check(all(matches.values()), "engineering mismatch")
    print("cross-device canary", matches, flush=True)


def commands(spec):
    from nopeworld.head.candidates import candidate_world_poses
    check(sha(Path(os.environ["A"])/"NoPeWorld-main/nopeworld/head/candidates.py")
          == CANDIDATES, "candidate drift")
    bank = []
    for axis in spec.axes:
        path = np.repeat(spec.poses[-1:], 5, axis=0)
        arc = np.linspace(0, .8, 5)
        path[:, :2, 3] = np.outer(arc, axis)
        batch = candidate_world_poses(path, arc, first=False)
        check(np.allclose(batch[[3, 2, 0], -1, :2, 3], np.outer(LENGTHS, axis)), "lengths")
        bank.append(batch)
    return to_ue(np.stack(bank))


def generate(out, train, dev):
    archived = {**sealed(train, "main"), **sealed(dev, "dev")}
    check(len(archived) == 234 and set(FRESH).isdisjoint(LAYOUTS["main"] + LAYOUTS["dev"]),
          "old census")
    pack = out/"pack"
    pack.mkdir()
    files, private, seen = {}, {}, set()
    for seed in FRESH:
        spec = make_layout(seed)
        pose, bank, bg = to_ue(spec.poses), commands(spec), background(spec)
        endpoints = set()
        for state in STATES:
            uid = key("e454", f"{seed}-{state}")
            rgb, counts = render(spec, state, bg)
            inputs = dict(rgb=rgb, pose=pose, commands=bank, camera=K)
            validate(inputs)
            endpoints.add(tuple(digest(v.tobytes()) for v in (rgb[0], rgb[-1], pose, bank)))
            seen.add(digest(rgb.tobytes()))
            path = pack/(uid+".npz")
            with path.open("xb") as stream:
                # Same key order as the archived input files, including the ZIP member order.
                np.savez(stream, rgb=rgb, pose=pose, camera=K, commands=bank)
            files[uid] = sha(path)
            private[uid] = dict(layout=seed, variant=state, rows=truth(spec, state),
                                centers=centers(spec, state).tolist(), visible=counts.tolist())
        check(len(endpoints) == 1, "unequal conditions")
        print("sealed layout", seed, len(files), flush=True)
    check(len(files) == len(seen) == len(set(files.values())) == 216, "incomplete panel")
    check(not set(archived).intersection(files) and
          not set(archived.values()).intersection(files.values()), "overlap with E4.53")
    store(pack/"index.json", dict(panel="fresh", entries=files))
    store(out/"private.json", private)
    store(out/"seal.json", dict(inputs=sha(pack/"index.json"), labels=sha(out/"private.json")))


if __name__ == "__main__":
    op = {"generate": generate, "canary": canary, "compare": compare}[sys.argv[2]]
    op(Path(sys.argv[1]), *map(Path, sys.argv[3:]))

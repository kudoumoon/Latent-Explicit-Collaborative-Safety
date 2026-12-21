"""Paired time parametrizations of an identical continuous observation path."""
import csv
from dataclasses import replace
from pathlib import Path
import sys

import numpy as np

from experiments.E4_52_history_binding.protocol import check, digest, sha, store
from experiments.E4_53_segment.audit import read
from experiments.E4_53_segment.pack import key, to_ue, validate
from experiments.E4_53_segment import scene
from experiments.E4_54_phase import inputs as previous

LAYOUTS = tuple(range(455101, 455125))
PANELS = ("warp", "uniform")
E54 = "d65c8a0b7eaa091e5ed5dbdcd5e43ce6ecb81fe8ef69a71f02ea7264b3cc0f30"


def archive(jobs, tag):
    index = Path("docs/goal/E4_54/runs.csv")
    check(sha(index) == E54, "parent ledger changed")
    with index.open(newline="") as f:
        row, = [v for v in csv.DictReader(f) if v["tag"] == tag]
    folder = Path((jobs/tag/"run").read_text().strip()).resolve(strict=True)
    check(folder.name == row["run"] and (folder/"exit").read_text().strip() == row["exit"] == "0"
          and (folder/"commit").read_text().strip() == row["commit"]
          and sha(folder/row["evidence"]) == row["sha256"], "parent changed " + tag)
    return folder, row["sha256"]


def polarity(seed):
    offset = seed-LAYOUTS[0]
    return (-1)**((seed % 8).bit_count() + offset//8)


def pace(seed):
    frames = np.arange(13)
    t = frames.astype(float)
    ix = frames[frames % 4 != 0]
    t[ix] += .75*polarity(seed)*(-1.)**(ix//4)*np.sin(np.pi*(ix % 4)/4)
    check(np.all(np.diff(t) > 0) and np.array_equal(t[::4], frames[::4]), "time reversal")
    return t


def motion(baseline):
    sign = 1 if baseline.seed % 2 else -1
    t = pace(baseline.seed)
    a = np.radians(sign*np.interp(t, [0, 4, 8, 12], [0, 90, 90, 0]))
    poses = baseline.poses.copy()
    poses[:, 1, 3] = np.interp(t, [0, 4, 8, 12], baseline.poses[::4, 1, 3])
    for i in np.flatnonzero(np.arange(13) % 4):
        c, s = np.cos(a[i]), np.sin(a[i])
        poses[i, :3, :3] = [[c, 0, s], [-s, 0, c], [0, -1, 0]]
    diff = np.any(poses != baseline.poses, axis=(1, 2))
    check(np.array_equal(diff, np.arange(13) % 4 != 0), "anchors or motion changed")
    return replace(baseline, poses=poses)


def near_mask(layout, state, counts):
    """Independent front-depth ordering for the closer post. Private audit only."""
    values = []
    for i, pose in enumerate(layout.poses):
        a, b, z = scene.pose_rays(pose)
        norm = a*a+b*b
        hits = []
        for x, y in scene.centers(layout, state) - pose[:2, 3]:
            dot = a*x + b*y
            disc = dot**2 - norm*(x*x+y*y-scene.POST**2)
            valid = (disc >= 0) & (dot > 0)
            distance = (dot-np.sqrt(np.maximum(0., disc)))/norm
            height = 1+z*distance
            hits.append(np.where(valid & (height >= 0.) & (height <= layout.height),
                                 distance[None, :], np.inf))
        mask = np.isfinite(hits[0]) & (hits[0] <= hits[1])
        check(mask.sum() == counts[i, 0], "rendered pixel ownership disagreement")
        values.append(digest(np.packbits(mask).tobytes()))
    return values


def seal_history(folder, spec, panel, state, bg, bank):
    rgb, counts = scene.render(spec, state, bg)
    uid = key("e455/"+panel, f"{spec.seed}-{state}")
    blob = dict(rgb=rgb, pose=to_ue(spec.poses), camera=scene.K, commands=bank)
    validate(blob)
    path = folder/"pack"/(uid+".npz")
    with path.open("xb") as f:
        np.savez(f, **blob)
    meta = dict(layout=spec.seed, variant=state, rows=scene.truth(spec, state),
                visible=counts.tolist(), anchors=digest(rgb[::4].tobytes()),
                endpoints=digest(rgb[[0, -1]].tobytes()), command=digest(bank.tobytes()),
                pose=digest(blob["pose"].tobytes()), frames=digest(rgb.tobytes()))
    if state in ("UX", "UV", "VX", "VU"):
        meta["near_masks"] = near_mask(spec, state, counts)
    return uid, sha(path), meta


def generate(out, train, dev, jobs):
    for bit in (1, 2, 4):
        for value in (False, True):
            signs = [polarity(i) for i in LAYOUTS if bool(i & bit) == value]
            check(signs.count(1) == signs.count(-1) == 6, "unbalanced timing signs")
    frozen, _ = archive(jobs, "s54fresh")
    check(sha(frozen/"pack/index.json") == read(frozen/"seal.json")["inputs"], "old inputs")
    prior = {**previous.sealed(train, "main"), **previous.sealed(dev, "dev"),
             **read(frozen/"pack/index.json")["entries"]}
    check(len(prior) == 450 and set(LAYOUTS).isdisjoint(
        previous.FRESH+scene.LAYOUTS["main"]+scene.LAYOUTS["dev"]), "seed overlap")
    clean = {p: {} for p in PANELS}
    private = {p: {} for p in PANELS}
    for panel in PANELS:
        (out/panel/"pack").mkdir(parents=True)
    pairs = []
    for seed in LAYOUTS:
        original = scene.make_layout(seed)
        specs = {"uniform": original, "warp": motion(original)}
        bank = previous.commands(original)
        linked = {}
        for panel in PANELS:
            spec = specs[panel]
            check(np.array_equal(previous.commands(spec), bank), "command drift")
            bg = scene.background(spec)
            group = {}
            for state in scene.STATES:
                uid, pin, row = seal_history(out/panel, spec, panel, state, bg, bank)
                clean[panel][uid] = pin
                private[panel][uid] = group[state] = row
            check(all(len({r[k] for r in group.values()}) == 1
                      for k in ("endpoints", "command", "pose")), "unmatched conditions")
            for q, r in ("UV", "VU"):
                x, y = group[q+"X"], group[q+r]
                pairs.append(dict(panel=panel, layout=seed, path=q,
                                  same_counts=all(a[0] == b[0] for a, b in
                                                  zip(x["visible"], y["visible"], strict=True)),
                                  same_masks=x["near_masks"] == y["near_masks"]))
            linked[panel] = group
        for state in scene.STATES:
            a, b = [linked[p][state] for p in PANELS]
            check(all(a[k] == b[k] for k in ("anchors", "command", "rows"))
                  and a["frames"] != b["frames"], "cross-template identity")
        print("paired", seed, polarity(seed), len(pairs), flush=True)
    keys = [uid for panel in PANELS for uid in clean[panel]]
    hashes = [v for panel in PANELS for v in clean[panel].values()]
    frames = [v["frames"] for p in PANELS for v in private[p].values()]
    check(len(keys) == len(set(keys)) == len(set(hashes)) == len(set(frames)) == 432
          and set(prior).isdisjoint(keys) and set(prior.values()).isdisjoint(hashes), "panel overlap")
    check(len(pairs) == 96 and {(v["panel"], v["layout"], v["path"]) for v in pairs} ==
          {(p, i, q) for p in PANELS for i in LAYOUTS for q in "UV"}, "near comparison census")
    receipts = {}
    for panel in PANELS:
        root = out/panel
        # Keep the frozen extractor's test-only panel token. It has no training fold.
        store(root/"pack/index.json", dict(panel="fresh", entries=clean[panel]))
        store(root/"private.json", private[panel])
        receipts[panel] = dict(inputs=sha(root/"pack/index.json"), labels=sha(root/"private.json"))
        store(root/"seal.json", receipts[panel])
    store(out/"pairs.json", pairs)
    store(out/"seal.json", dict(panels=receipts, pairs=sha(out/"pairs.json")))
    print("complete", len(keys), "same_masks", sum(x["same_masks"] for x in pairs), flush=True)


if __name__ == "__main__":
    generate(*map(Path, sys.argv[1:]))

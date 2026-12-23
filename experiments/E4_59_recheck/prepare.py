"""Convert archived maps to candidate/source features. Keep depth/targets separate."""
import csv
import json
from multiprocessing import get_context
from pathlib import Path
import sys

import numpy as np

from experiments.E4_52_history_binding.protocol import check, sha, store
from experiments.E4_53_segment.scene import make_layout, LENGTHS, STATES
from experiments.E4_53_segment.pack import key, to_ue
from experiments.E4_55_evidence.inputs import motion
from .physical import replay, sensor, physical_features, supervision

INDEX = "c3e67dd6fdce40d0708ec87b7f3f8e321ce063555ae604ceea0e920dd5456cac"
MAPS = "c0292289c8fa82d9c57f032163ad43ea5be8febfef3741a612376bf813cb5ab7"


def archive(folder, stage, pin, tag):
    index = Path("docs/goal")/stage/"runs.csv"
    check(sha(index) == pin, "archive index")
    with index.open(newline="") as f:
        r, = [r for r in csv.DictReader(f) if (r.get("tag") or r.get("task")) == tag]
    root = Path("outputs")/folder/r["run"]
    meta = root/r["evidence"]
    check((root/"exit").read_text().strip() == "0" and sha(meta) == r["sha256"]
          and (root/"commit").read_text().strip() == r["commit"], tag)
    return root, json.loads(meta.read_text())


def aggregate(x):
    """[6,6240] to [6,300], summing source tokens and prefix segments."""
    z = np.broadcast_to(x, (6, 6240)).reshape(6, 4, 30, 52)[:, 1:]
    ids = np.floor((np.arange(52)+.5)*10/52).astype(int)
    bins = np.eye(10)[ids]
    pooled = z.reshape(6, 3, 10, 3, 52).sum(3) @ bins
    return pooled.reshape(2, 3, 300).cumsum(1).reshape(6, 300)


def sources(z):
    s, left, right = z["score"]
    def stats(a, b):
        return np.stack([aggregate(a), aggregate(abs(a)), aggregate(b), aggregate(abs(b))], -1)
    item = dict(w=aggregate(z["window"])[..., None],
                marginal=stats(z["attention"], z["value"]),
                pair=stats(s, s-(left+right)/2), shifted=stats(left, right))
    check(all(np.isfinite(v).all() for v in item.values()), "source feature")
    return item


def endpoints(commands):
    # Slice the pose first. Mixed list and integer indexing can reorder the axes.
    pos = commands[:, :, -1, :3, 3]
    return np.take(pos, [3, 2, 0], axis=1).reshape(6, 3)


def history(job):
    out, panel, layout, state, uid, pack, pin, maps, seal = job
    check(sha(pack) == pin and sha(maps) == seal, "historical data drift "+uid)
    spec = make_layout(layout)
    if panel == "warp":
        spec = motion(spec)
    depth = sensor(spec, state)
    with np.load(pack, allow_pickle=False) as x:
        poses = x["pose"]
        check(np.array_equal(poses, to_ue(spec.poses)), "pose link")
        end = endpoints(x["commands"])
        expect = (spec.axes[:, None]*np.asarray(LENGTHS)[None, :, None]).reshape(6, 2)
        check(np.allclose(end[:, :2], expect, rtol=0, atol=1e-6), "command link")
    paths = np.stack((np.broadcast_to(poses[-1, :3, 3], end.shape), end), 1)
    with np.load(maps, allow_pickle=False) as z:
        item = sources(z)
    snap, events = replay(depth, poses)
    g, direct, records = zip(*(physical_features(snap, path) for path in paths))
    gaps, full = zip(*(supervision(depth, poses, path) for path in paths))
    folder = out/uid
    folder.mkdir()
    store(folder/"trace.json", dict(events=events, query=records))
    for f, obj in [("features", dict(**item, g=g, direct=direct)),
                   ("sensor", dict(depth=depth, poses=poses, paths=paths)),
                   ("supervision", dict(gaps=gaps, full=full))]:
        with (folder/(f+".npz")).open("xb") as stream:
            np.savez(stream, **obj)
    return dict(uid=uid, panel=panel, layout=layout, state=state,
                files={f.name: sha(f) for f in folder.iterdir()})


def main(out):
    base, raw = archive("E4_55_evidence", "E4_55", INDEX, "s55inputs")
    jobs = []
    for panel in ("warp", "uniform"):
        folder = base/panel/"pack"
        check(sha(folder/"index.json") == raw["panels"][panel]["inputs"], panel)
        images = json.loads((folder/"index.json").read_text())["entries"]
        source, meta = archive("E4_57_pair", "E4_57", MAPS, "s57"+panel)
        check(set(images) == set(meta["files"]) and len(images) == 216, "map census")
        for layout in range(455101, 455125):
            for state in STATES:
                uid = key("e455/"+panel, f"{layout}-{state}")
                jobs.append((out, panel, layout, state, uid, folder/(uid+".npz"), images[uid],
                             source/(uid+".npz"), meta["files"][uid]))
    records = []
    with get_context("spawn").Pool(4) as pool:
        for n, row in enumerate(pool.imap(history, jobs), 1):
            records.append(row)
            if n == 1 or n % 18 == 0:
                print(n, row["uid"], flush=True)
    check(len({x["uid"] for x in records}) == 432, "duplicate history")
    store(out/"prepared.json", dict(records=records, parent=[INDEX, MAPS]))


if __name__ == "__main__":
    main(Path(sys.argv[1]))

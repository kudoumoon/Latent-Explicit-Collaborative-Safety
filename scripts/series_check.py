"""Post-child integrity and supply gates. Full scoring remains a separate job."""
from hashlib import sha256
import json
from pathlib import Path

from experiments.E4_29_increment.run import check
from experiments.E4_38_reread.routes import SEEDS, cases, plans, read_requests


def fingerprint(path):
    h = sha256()
    check(not path.is_symlink() and path.is_file(), "invalid file")
    with path.open("rb") as f:
        while part := f.read(4*2**20):
            h.update(part)
    return h.hexdigest()


def verified(path, pin):
    check(fingerprint(path) == pin, "digest drift: "+path.name)


def lines(path):
    return list(map(json.loads, path.read_bytes().splitlines()))


def expected(part):
    addresses = read_requests()
    seeds = SEEDS[part*2:part*2+2]
    return [(seed, world, side, n, op["arm"], op["alias"], op["operator"])
            for seed, world, side in cases(seeds)
            for n in (0, 1) for op in plans(addresses[seed, world, side])]


def generation(data, index, seal, events):
    path = data/"generations.jsonl"
    verified(path, seal["generations"])
    rows = lines(path)
    check(seal["shard"] == index and len(rows) == seal["rows"] == 64 and
          rows == [r for r in events if r.get("stage") == "generation"], "incomplete generations")
    check([r["seed"] for r in events if r.get("stage") == "checkpoint"] ==
          list(SEEDS[2*index:2*index+2]), "layout checkpoints")
    check(sum(r.get("stage") == "reverse" for r in events) == (2 if not index else 0),
          "reverse checks")
    files = {}
    for row, key in zip(rows, expected(index), strict=True):
        check(tuple(row[k] for k in ("seed", "world", "side", "n", "arm", "alias", "operator"))
              == key, "arm or input drift")
        if row["alias"] is not None:
            check("file" not in row and "saved" not in row, "alias payload")
            continue
        name = "final_"+"_".join(map(str, key[:5]))+".npy"
        check(row["file"] == name and len(row["trace"]) == 4 and
              row["saved"]["final"]["native"] == row["trace"][-1]["after"], "trajectory")
        files[name] = row["saved"]["final"]["digest"]
    check(len(files) == seal["endpoints"] == (48, 52, 48, 44, 62, 52)[index], "endpoint census")
    return files


def decoded(data, index, seal, events):
    path = data/"videos.jsonl"
    verified(path, seal["videos"])
    rows = lines(path)
    check(seal["part"] == index and len(rows) == seal["rows"] == 192 and
          [dict(stage="video", **r) for r in rows] ==
          [r for r in events if r.get("stage") == "video"], "decode events")
    keys = [k[:6] for i in range(index*3, index*3+3) for k in expected(i)]
    files = {}
    for r, k in zip(rows, keys, strict=True):
        check(tuple(r[n] for n in ("seed", "world", "side", "n", "arm", "alias")) == k,
              "decode arm")
        if k[-1] is not None or k[4] == "native":
            check("file" not in r, "duplicate video")
        else:
            name = "video_"+"_".join(map(str, k[:5]))+".npy"
            check(r["file"] == name, "video filename")
            files[name] = r["file_sha256"]
    check(len(files) == seal["clips"] == (124, 134)[index], "video census")
    return files


def codec(data, index, seal, events):
    entries = (data/"events.jsonl").read_bytes().splitlines(keepends=True)
    check(seal["events_before_end"] == sha256(b"".join(entries[:-1])).hexdigest(),
          "codec event digest")
    a, b = data/"encodings.jsonl", data/"cells.jsonl"
    verified(a, seal["encodings"])
    verified(b, seal["cells"])
    rows, cells = lines(a), lines(b)
    check(index == 0 and len(rows) == 48 and len(cells) == 192 and
          rows == [r for r in events if r.get("stage") == "encoded"] and
          cells == [r for r in events if r.get("stage") == "cell"] and
          sum(r.get("stage") == "checked" for r in events) == 48, "codec events")
    files = {s["file"]: s["file_sha256"] for row in rows for s in row["streams"]}
    check(len(files) == seal["encoded"] == 96, "code census")
    files.update({r["file"]: r["file_sha256"] for r in cells if not r["reused"]})
    check(sum(r["reused"] for r in cells) == seal["reused"] == 48 and
          len(files) == 240 and seal["clips"] == 144, "codec views")
    return files


def verify_outputs(folder, family, index):
    data = Path(folder)/"data"
    path = data/("capture.json" if family == "codec" else "seal.json")
    seal = json.loads(path.read_bytes())
    events = lines(data/"events.jsonl")
    check(events and events[-1] == dict(stage="end", **seal), "missing final event")
    from scripts import write_jobs as jobs
    if family in jobs.STAGE:
        validate = jobs.generation if family.startswith("write") else jobs.display
        files = validate(data, index, seal, events, family.endswith("_probe"))
    else:
        files = {"gen": generation, "video": decoded, "codec": codec}[family](data, index, seal, events)
    check(set(files) == {p.name for p in data.glob("*.npy")} and
          not any(p.suffix in (".part", ".partial") for p in data.iterdir()), "uncommitted arrays")
    for name, pin in files.items():
        check(Path(name).name == name, "unexpected path")
        verified(data/name, pin)
    return {"files": len(files), "manifest": fingerprint(path),
            "bytes": sum(p.stat().st_size for p in data.iterdir())}

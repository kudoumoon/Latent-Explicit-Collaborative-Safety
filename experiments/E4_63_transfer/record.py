"""Pinned archives shared by the two diagnostics."""
import csv
import gzip
import hashlib
import json
from pathlib import Path

C = Path("docs/goal/E4_61C/data")
D = Path("docs/goal/E4_62/data")


def check(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def write(path, rows):
    with path.open("x", newline="") as stream:
        out = csv.DictWriter(stream, list(rows[0]), lineterminator="\n")
        out.writeheader()
        out.writerows(rows)


def pins():
    for root, digest in ((C, "4d96886343bec4bfeb08db6b2c36dfc8b64e80afd12f3867296dcbde02606f26"),
                         (D, "60aff860348e58500fbd47ce1abf4f1c0380ccd708be13ef4b2d846d91e0e0f8")):
        index = root/"SHA256SUMS"
        check(sha(index) == digest, "input index")
        for line in index.read_text().splitlines():
            h, file = line.split()
            check(sha(root/file) == h, file)


def finish(out, **meta):
    meta["files"] = {p.name: sha(p) for p in sorted(out.glob("*.csv*"))}
    with (out/"done.json").open("x") as f:
        json.dump(meta, f, allow_nan=False, sort_keys=True)
        f.write("\n")
    print(meta, flush=True)


def last(ticks, key):
    return max((t for t, r in enumerate(ticks) if int(r[key]) > 0), default=-1)


def audit(out):
    pins()
    env = read(C/"environment.csv")
    with gzip.open(C/"histories.jsonl.gz") as stream:
        history = [json.loads(x) for x in stream]
    loss = read(C/"loss.csv")
    gaps = read(D/"gaps.csv")
    addresses = read(D/"addresses.csv")
    records = read(D/"physical.csv")
    phys = {(int(r["case"]), int(r["removed"])): r for r in records}
    check(len(phys) == len(records) == 17640 and len(history) == 1764, "physical keys")
    errors = [i for i, r in enumerate(env) if r["truth"] == "PENETRATION" and r["decision"] == "PASS"]
    check(len(errors) == 252 and len(loss) == 13*len(errors), "trace coverage")
    rows = []
    for j, i in enumerate(errors):
        base, g, a = env[i], gaps[i], addresses[i]
        src, gone = phys[i, 0], phys[i, 1]
        h, side = divmod(i//3, 2)
        check(int(base["history"]) == h == history[h]["number"] and int(base["side"]) == side
              and i == int(g["case"]) == int(a["case"]), "join")
        counts = [f[side] for f in history[h]["counts"]]
        ticks = loss[j*13:(j+1)*13]
        check(all(int(r["case"]) == i and int(r["tick"]) == t and int(r["history"]) == h
                  for t, r in enumerate(ticks)), "loss")
        (lost,) = [t for t, r in enumerate(ticks) if r["last_loss"]]
        check(ticks[lost]["last_loss"] == "denied" and lost == last(ticks, "denied")
              and sum(int(r["raw"]) > 0 for r in ticks) == int(base["witness_frames"]), "time")
        dep, rgb = [max((t for t, c in enumerate(counts) if c[k]), default=-1) for k in (0, 1)]
        rows.append(dict(case=i, side=side, view=base["view"], length=base["length"],
                         depth=dep, rgb=rgb, lost=lost, raw=last(ticks, "raw"),
                         kept=last(ticks, "retained"), accepted=last(ticks, "accepted"),
                         rep=src["rep"], rep_gap=src["rep_gap"], removed_rep=gone["rep"],
                         removed_gap=gone["rep_gap"], removed_v3=gone["v3"],
                         removed_rgb=gone["rgb_gap"], change_depth=gone["new_depth"],
                         change_rgb=gone["new_rgb"], av=a["AV"], av_gap=g["AV_gap"]))
    write(out/"timeline.csv", rows)
    finish(out, cases=len(rows), histories=len({r["case"]//6 for r in rows}))


if __name__ == "__main__":
    import sys
    audit(Path(sys.argv[1]))

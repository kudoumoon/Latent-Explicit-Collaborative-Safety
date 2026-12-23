"""Compare every reversal decision to the corresponding original case."""
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT/"data"
C = ROOT.parent/"E4_61C/data"
D = ROOT.parent/"E4_62/data"


def read(file):
    with file.open(newline="") as stream:
        return list(csv.DictReader(stream))


def sha(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def main():
    meta = json.loads((DATA/"s63rph_receipt.json").read_bytes())
    assert meta["parent"] == sha(DATA/"s63rp_receipt.json")
    assert sha(DATA/"physical.csv") == meta["physical"] and sha(DATA/"ticks.csv") == meta["ticks"]
    env, rev = read(C/"environment.csv"), read(DATA/"physical.csv")
    assert len(env) == len(rev) == 10584
    with gzip.open(C/"histories.jsonl.gz") as stream:
        trace = [json.loads(x) for x in stream]
    ticks = defaultdict(list)
    for r in read(DATA/"ticks.csv"):
        ticks[int(r["case"])].append(r)
    assert len(ticks) == 4536
    groups = defaultdict(Counter)
    transitions = defaultdict(Counter)
    for i, (o, r) in enumerate(zip(env, rev, strict=True)):
        side, h = int(o["side"]), int(o["history"])
        assert int(r["case"]) == i == h*6+side*3+i%3 and r["truth"] == o["truth"]
        view = o["view"]
        prev = trace[h]["counts"]
        if view == "missing":
            assert r["snapshot"] == trace[h]["snapshot"]
        if r["truth"] == "PENETRATION":
            frames = ticks[i]
            assert [int(x["tick"]) for x in frames] == list(range(13))
            for key in ("raw", "accepted", "retained", "denied"):
                assert int(r[key]) == max((t for t, x in enumerate(frames) if int(x[key]) > 0), default=-1)
        original = max((t for t, pixels in enumerate(prev) if pixels[side][1]), default=-1)
        for key in ("all", view, view+"/"+o["side"], "side"+o["side"],
                    view+"/"+o["angle"]+"/"+o["approach"]):
            c = groups[key]
            c["n"] += 1
            transitions[key][r["truth"]+"/"+o["decision"]+"/"+r["decision"]] += 1
            c["orig_rgb_last_sum"] += original
            c["rev_rgb_last_sum"] += int(r["rgb_last"])
            c["earlier"] += int(int(r["rgb_last"]) < original)
            c["later"] += int(int(r["rgb_last"]) > original)
            if r["truth"] != "PENETRATION":
                continue
            was = o["decision"] == "PASS"
            now = r["decision"] == "PASS"
            c["original_errors"] += int(was)
            c["reverse_errors"] += int(now)
            c["both"] += int(was and now)
            if now:
                c["denied"] += int(r["loss"] == "denied")
                c["rgb_at"] += int(int(r["rgb_at"]) > 0)
                c["no_depth_at"] += int(int(r["depth_at"]) == 0)
                c["next"] += int(int(r["raw"])+1 == int(r["retained"])+1 == int(r["lost"]))
                c["thin"] += int(float(o["radius"]) == .008)
                for k in ("rep", "rgb", "bound", "random"):
                    c[k] += int(bool(r[k+"_gap"]) and float(r[k+"_gap"]) < -.001)
    return dict(groups=groups, transitions=transitions)


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, sort_keys=True, allow_nan=False))

"""Verify summary identities, optionally using the trusted archived window table."""
import json
from pathlib import Path
import sys


def verify(ok):
    if not ok:
        raise ValueError("C0 receipt mismatch")


def main():
    obj = json.loads(Path(__file__).with_name("summary.json").read_text())
    for split in ("train", "dev"):
        x = obj[split]
        verify(sum(x["reasons"].values()) == x["calls"] == sum(x["scope"].values()))
        verify(x["hard"] <= x["all_hard"] <= x["possible"])
        if len(sys.argv) == 2:
            rows = [json.loads(line) for line in Path(sys.argv[1]).read_text().splitlines()]
            used = [r for r in rows if r["split"] == split and r["use"] and r["reason"] == "paired"]
            verify(len(used) == x["paired"] and len({r["group"] for r in used}) == x["units"])
            views = [v for r in used for v in r["views"]]
            verify(all(len(v["pairs"]) == min(64, v["eligible"]) for v in views))
            verify(sum(v["eligible"] for v in views) == x["possible"])
            verify(sum(v["all_hard"] for v in views) == x["all_hard"])
            pp = [p for v in views for p in v["pairs"]]
            verify(len(pp) == x["pairs"])
            verify(sum(p[2] > 0 for p in pp) == x["pos_correct"])
            verify(sum(p[3]+p[4] > 0 for p in pp) == x["rotation_correct"])
            verify(sum(p[2] <= 0 and p[3]+p[4] <= 0 for p in pp) == x["hard"])
        print(split, x["units"], x["rotation_correct"], x["pairs"], x["all_hard"], x["possible"])
    gate = bool(obj["train"]["units"] and obj["dev"]["units"] and obj["dev"]["hard"]
                and not obj["cross_split_clips"])
    verify(gate == obj["proceed"])
    print("proceed", gate)


if __name__ == "__main__":
    main()

"""Make a shareable receipt after jobs finish. No hostnames, launch arguments or raw examples."""
import argparse
import csv
import datetime as dt
import hashlib
import json
from pathlib import Path

PACKAGE = "19e97fd5a8c385b961313b783133879fb2e1023f66f8d3e282da27dfd4e8c2bd"
EVIDENCE = {"capture": "flow.json", "gradients": "gradients.json",
            "source_audit": "sources.json", "attribute": "components.json",
            "analysis": "result.json"}


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def text(path):
    return path.read_text().strip()


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def receipt(job):
    path = Path(text(job/"run")).resolve(strict=True)
    check(path.parent.name == "E4_56_flow" and path.name.startswith("run_"), "run folder")
    check(text(path/"branch") == "research/e4-v2" and text(path/"exit") == text(job/"exit")
          and sha(path/"packages") == PACKAGE and sha(path/"launch.sh") == sha(job/"start"),
          "inconsistent execution")
    args = text(path/"args").splitlines()
    evidence = "pilot.json" if args[:2] == ["source_audit", "pilot"] else EVIDENCE[args[0]]
    if int(text(job/"exit")) != 0:
        evidence = "log"
    row = dict(tag=job.name, run=path.name, commit=text(path/"commit"),
               start_utc=text(path/"start"), end_utc=text(path/"end"), exit=int(text(path/"exit")),
               evidence=evidence, sha256=sha(path/evidence), log_sha256=sha(path/"log"),
               packages=sha(path/"packages"), launch=sha(path/"launch.sh"),
               arguments=sha(path/"args"), git_status=sha(path/"status"),
               card="", acquired_utc="", card_seconds="", peak_allocated_mib="",
               peak_reserved_mib="", peak_process_mib="", least_free_mib="",
               samples="", nvml_sha256="", verified_histories="")
    if args[0] == "capture":
        log = (path/"log").read_text().splitlines()
        trace = path/"nvml.jsonl"
        if not trace.exists():
            check(row["exit"] != 0, "missing telemetry")
            return row
        active = json.loads(log[0])
        check(active["task"] == job.name and len(active["cards"]) == 1, "wrong task")
        utc = dt.datetime.fromtimestamp(active["utc"], dt.timezone.utc)
        lines = list(map(json.loads, trace.read_text().splitlines()))
        check(all(a["utc"] < b["utc"] for a, b in zip(lines, lines[1:])), "telemetry clock")
        row.update(card=active["cards"][0], acquired_utc=utc.isoformat(),
                   peak_process_mib=max(r["used"] for r in lines)/2**20,
                   least_free_mib=min(r["free"] for r in lines)/2**20,
                   samples=len(lines), nvml_sha256=sha(trace),
                   verified_histories=sum(s.startswith("verified ") for s in log),
                   card_seconds=(dt.datetime.fromisoformat(row["end_utc"].replace("Z", "+00:00"))-
                                 utc).total_seconds())
        if row["exit"] == 0:
            item = json.loads((path/evidence).read_text())
            check(len(item["entries"]) == row["verified_histories"] ==
                  (216 if item["mode"] == "full" else 1), "history count")
            row.update(peak_allocated_mib=item["peak_allocated"]/2**20,
                       peak_reserved_mib=item["peak_reserved"]/2**20)
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("jobs", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    paths = list(args.jobs.iterdir())
    check(all(p.name.startswith("s56") and p.is_dir() for p in paths), "wrong job root")
    records = sorted((receipt(p) for p in paths), key=lambda r: r["run"])
    check(len({r["run"] for r in records}) == len(records), "duplicate job")
    with args.dest.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    print("jobs", len(records), "GPU seconds after allocation",
          round(sum(row["card_seconds"] for row in records if row["card"] != ""), 3))
    print("ledger", sha(args.dest))


if __name__ == "__main__":
    main()

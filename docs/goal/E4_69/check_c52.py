"""Verify public V4 compatibility records with Python's standard library."""
from collections import Counter, defaultdict
from pathlib import Path
import csv
import gzip
import hashlib
import json


ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent / "results"
OLD = HERE / "c41_48"
NEW = HERE / "c52"


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def audit():
    for name in ("V3", "V4"):
        manifest = json.loads((ROOT / f"configs/spatial_memory/{name}.json").read_bytes())
        for path, expected in manifest["sha256"].items():
            check(digest((ROOT / path).read_bytes()) == expected, path)
    prior = next(x for x in json.loads((OLD/"jobs.json").read_bytes())
                 if x["job"] == "e469permit1")["sha256"]
    metrics = json.loads((NEW/"compatibility.json").read_bytes())
    for name in ("schedule.json", "replay.json"):
        check(metrics["inputs"][name] == prior[name], name)
    cases = OLD/"c47_cases.csv"
    check(digest(cases.read_bytes()) == prior["cases.csv"], "C47 cases")
    raw = gzip.decompress((NEW/"checks.jsonl.gz").read_bytes())
    check(digest(raw) == "c84d9fca72479849d71592d171126c29e18e74cf9800fdc1474ef7fc4523888b",
          "C52 checks")
    jobs = json.loads((NEW/"jobs.json").read_bytes())
    check(len(jobs) == 4 and all(j["exit"] == 0 for j in jobs), "job status")
    for j in jobs:
        if j["mode"] == "replay":
            check(j["sha256"]["checks.jsonl"] == digest(raw)
                  and j["sha256"]["compatibility.json"] == digest((NEW/"compatibility.json").read_bytes()),
                  "archive digest")
    events = defaultdict(list)
    for line in raw.splitlines():
        e = json.loads(line)
        check(not e["differences"] and e["more"] == (e["next_q"] is not None), "receipt")
        events[(e["branch"], e["arm"], *e["key"])].append(e)
    check(len(events) == metrics["requests"] == 5670 and not metrics["mismatches"], "cases")
    totals = defaultdict(Counter)
    seen = set()
    with cases.open() as stream:
        for row in csv.DictReader(stream):
            key = row["scene"], row["mode"], *map(int, (row["history"], row["side"], row["prefix"]))
            trace = events.pop(key)
            last = trace[-1]
            check(last["seq"] not in seen, "duplicate")
            seen.add(last["seq"])
            for j, e in enumerate(trace):
                check(e["seq"] == last["seq"] and e["stage"] == trace[0]["stage"] + j,
                      "order")
                check(not e["contact"] or e["state"] == "PASS", "contact")
                if e["forced"]:
                    check(e is last and e["state"] == "UNKNOWN", "expiry")
                if e is not last:
                    step = trace[j+1]
                    check(e["state"] == "UNKNOWN" and
                          (e["next_q"] == step["q"] if e["stage"] else e["q"] == step["q"]),
                          "renewal")
            cost = sum(e["count"] for e in trace)
            check(cost == int(row["paid"]) <= 64 and not last["more"]
                  and last["state"] == row["status"] and int(last["contact"]) == int(row["contact"])
                  and last["q"] == float(row["q"]), "C47 terminal proof")
            t = totals[row["mode"]]
            t.update(paid=cost, calls=len(trace), contact=int(last["contact"]),
                     late=sum(e["forced"] for e in trace), requests=1)
            t[last["state"]] += 1
    check(not events and dict(totals) == metrics["per_arm"], "arm breakdown")
    check(sum(t["calls"] for t in totals.values()) == metrics["calls"] == 7998, "calls")
    print("V3/V4 pins OK. C47: 5670 paired requests, 7998 receipts, one expiry.")


if __name__ == "__main__":
    audit()

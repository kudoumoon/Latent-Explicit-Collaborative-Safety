"""Verify public development ledgers without private images or model weights."""
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[3]
BASE = Path(__file__).resolve().parent/"results"


def read(name):
    return json.loads((BASE/(name+".json")).read_bytes())


def table(name):
    with (BASE/(name+".csv")).open() as f:
        return list(csv.DictReader(f))


def check(x):
    if not x:
        raise ValueError("C68 ledger discrepancy")


def posts():
    sizes = read("c68/sizes")
    check(sizes["keys"] == read("c56/sizes")["keys"])
    old = {(r["scene"], r["mode"], int(r["row"])): r for r in table("c56/charges")}
    charges = table("c68/charges")
    cases = table("c68/cases")
    receipts = read("c68/posts_check")
    groups = defaultdict(list)
    for scene, mode, i, stage, n, ms, win, expired, brake, action, state in read("c68/timing"):
        check(ms >= 0 and expired == (ms >= win-2) and not brake)
        check(not expired or (state, action) == ("UNKNOWN", "STOP"))
        groups[scene, mode, i].append((stage, n, ms, win, state))
    check(len(groups) == len(charges) == len(cases) == 3402)
    seen = set()
    index = {tuple(k): i for i, k in enumerate(sizes["keys"])}
    by_key = {(c["scene"], c["mode"], index[tuple(int(c[k]) for k in
               ("history", "side", "prefix"))]): c for c in cases}
    check(len(by_key) == len(cases))
    for a in charges:
        s, m, i = key = a["scene"], a["mode"], int(a["row"])
        check(key not in seen and a == old[key])
        seen.add(key)
        c = by_key[key]
        check((s, m, a["state"], a["contact"], a["q"], a["paid"]) ==
              (c["scene"], c["mode"], c["status"], c["contact"], c["q"], c["paid"]))
        check([int(c[k]) for k in ("history", "side", "prefix")] == sizes["keys"][i])
        steps = groups[key]
        check([x[0] for x in steps] == list(range(int(not int(a["probe"])), steps[-1][0]+1)))
        check(len(steps) == int(a["calls"]) and steps[-1][-1] == c["status"])
        check(sum(x[1] for x in steps) == int(c["paid"]) <= 64)
        check(float(c["brake"]) >= 0 and int(a["probe"]) == sizes["widths"][m][i])
    for m in ("C24", "E2", "H2"):
        pay = [x for k, rows in groups.items() if k[1] == m for x in rows]
        counts = Counter((c["truth"], c["status"]) for c in cases if c["mode"] == m)
        b = receipts[m]
        check(len(pay) == b["calls"] and sum(x[1] for x in pay) == b["columns"])
        check(sum(counts.values()) == b["requests"] == 1134)
        check(sum(x[0] == 0 for x in pay) == b["probes"] and b["expired"] == 0)
        check(not b["past_brake"] and not b["past_window"])
        print(m, counts, b["columns"], len(pay), "median/max ms",
              median(x[2] for x in pay), max(x[2] for x in pay))
    for r, raw in zip(read("c68/faults"), ["PASS", "UNKNOWN"], strict=True):
        a, = r["paid"]
        t, = r["trace"]
        check(a["raw"][1]["state"] == raw and t["forced"] and 23 <= t["ms"] < 25)
        check(t["action"] == "STOP" and t["state"] == "UNKNOWN" and not t["more"])
        check(not r["committed"] and len(a["cols"]) == t["count"] == 2)


def home():
    orders = read("c68/orders")
    labels = {(x["arm"], x["i"]): x for x in read("c68/home")}
    old = {(x["arm"][-1], x["i"]): x for x in read("c65/home")
           if x["arm"] in ("fieldH", "fieldG") and x["width"] == 40}
    rank = {x["pair"]: x for x in read("c65/rank")}
    admitted = {x["i"]: x for x in read("c65/admitted")}
    check(len(orders) == len(labels) == len(set(x["request"] for x in orders)) == 32)
    check(labels.keys() == old.keys() == {(x["arm"], x["i"]) for x in orders})
    for j, row in enumerate(orders):
        m, i = key = row["arm"], row["i"]
        y, ref = labels[key], old[key]
        check(all(y[k] == ref[k] for k in ("truth", "tick", "timely", "ref")))
        check(row["request"] == f"{admitted[i]['snapshot']}/{i}/{j}")
        check(row["state"] == "UNKNOWN" and not row["committed"])
        check(row["slots"] == sorted(set(admitted[i][m]["slots"])))
        check(row["restored"] == len(admitted[i][m]["restored"]))
        check(row["probability"] == rank[i//2]["risks"][i%2][m])
        check(row["rank"] == j%2 == int(rank[i//2]["first"][m] != i))
        check(row["paid"] == ref["paid"] == 40*len(row["steps"]))
        check(row["warning"] == bool(y["tick"]) and len(row["steps"]) == (y["tick"] or 17))
        for t, (a, b) in enumerate(zip(row["steps"], ref["trace"], strict=True), 1):
            check(a["t"] == t and len(set(a["cols"])) == len(a["cols"]) == 40)
            check(a["cols"][32:] == b["extra"] and a["repeat"] == b["repeat"])
            check(a["proof"] == (y["ref"] if t == y["tick"] else None))
    for m in ("H", "G"):
        sub = [x for x in labels.values() if x["arm"] == m]
        print(m, Counter((x["truth"], bool(x["tick"]), x["timely"]) for x in sub),
              sum(x["paid"] for x in orders if x["arm"] == m))


if __name__ == "__main__":
    jobs = read("c68/jobs")
    for path, digest in jobs["sha256"].items():
        check(hashlib.sha256((ROOT/path).read_bytes()).hexdigest() == digest)
        if "/results/" in path:
            check(any(j["files"].get(Path(path).name) == digest for j in jobs["runs"]))
    posts()
    home()
    print("C68 public receipts OK")

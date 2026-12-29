"""Second implementation of the C5 billing, eligibility and decision audit. Stdlib only."""
from collections import Counter, defaultdict
import csv
import gzip
from hashlib import sha256
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
OLD = ROOT/"docs/goal/E4_68C/c68dispatch1.dispatch_requests.csv"
PIN = "c284039fc15b59cf20e8285a982f85d9cc5aa440978d7bbad423213c82283f6f"
MODELS = [m+str(s) for m in ("geometry", "pixels", "clearance", "delta_old") for s in range(6801, 6804)]
ARMS = {"v3", "center", "old_count", "center_old"} | {
    policy + "/" + m for m in MODELS for policy in ("risk", "source", "union", "always", "frozen", "post")}


def check(ok, message):
    if not ok:
        raise ValueError(message)


def load(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def verify(folder):
    check(sha256(OLD.read_bytes()).hexdigest() == PIN, "ledger sha")
    manifest = load(folder/"panel.csv")
    check([int(r["request"]) for r in manifest] == list(range(1008)), "complete request set")
    check(Counter(r["truth"] for r in manifest) == dict(FREE=568, CONTACT=44, PENETRATION=396),
          "truth totals")
    bills = load(folder/"purchases.csv")
    observed = {(int(r["request"]), r["site"]): (r["hits"], r["refuted"]) for r in bills}
    masks = {(int(r["request"]), r["site"]): r["mask"] for r in bills}
    check(len(observed) == len(bills), "duplicate kernels")
    paid, coverage = Counter(), set()
    proposal, second = {}, {}
    with OLD.open(newline="") as f:
        for row in csv.DictReader(f):
            k = int(row["history"])*6 + int(row["side"])*3 + int(row["prefix"])
            arm = row["model"]
            ref = manifest[k]
            check(all(row[c] == ref[c] for c in ("history", "side", "prefix", "truth", "V3"))
                  and int(ref["group"]) == k//42, "unpaired original request")
            if row["V3"] == "PASS":
                if row["stage"] == "self":
                    proposal[k, arm] = (row["proposal"], float(row["p"]), float(row["q"]))
                else:
                    check(row["first"] == ref["center"], "wrong anchor")
                    second[k, arm] = row["post_site"]
            if row["refuted_bits"]:
                check(masks[k, row["first"]] == row["refuted_bits"], "full prefix feedback")
            for j, key in enumerate(("first", "second"), 1):
                if row[key]:
                    t = (k, row[key])
                    coverage.add(t)
                    paid[row["stage"]+str(j)] += 1
                    check(observed[t] == (row["count"+str(j)], row["refuted"+str(j)]),
                          "paid count or refutation mismatch")
    check(len(coverage) == 1202 and sum(paid.values()) == 26096, "original ledger scope")
    check({(int(r["request"]), r["site"]) for r in bills if r["historical"] == "1"} == coverage,
          "receipt scope")
    group, panel_traces, purchased = defaultdict(Counter), defaultdict(dict), set()
    with gzip.open(folder/"traces.csv.gz", "rt", newline="") as f:
        for row in csv.DictReader(f):
            k = int(row["request"])
            method = row["arm"]
            check(method in ARMS and method not in panel_traces[k], "invalid arm")
            r = manifest[k]
            center = r["center"]
            c = int(center)
            sites = [str(c+(j//3-1)*26+j%3-1) for j in range(9)]
            priority = sorted(range(9), key=lambda i: (-int(r["old"+str(i)]),
                                                     (i//3-1)**2+(i%3-1)**2, i))
            old = [sites[i] for i in priority]
            initial = r["V3"]
            expected = []
            if initial == "PASS" and method != "v3":
                mode, _, name = method.partition("/")
                if mode in ("center", "center_old", "frozen", "post"):
                    expected = [center]
                    if int(observed[k, center][0]) == 0:
                        if mode == "center_old":
                            expected.append(next(t for t in old if t != center))
                        elif mode == "post":
                            expected.append(second[k, name])
                        elif mode == "frozen":
                            site = proposal[k, name][0]
                            if site != center:
                                expected.append(site)
                elif mode == "old_count":
                    expected = [old[0]]
                else:
                    site, risk, support = proposal[k, name]
                    if mode == "always" or (mode in ("risk", "union") and risk >= .5) or (
                            mode in ("source", "union") and support >= .5):
                        expected = [site]
            check(len(expected) == len(set(expected)) == int(row["blocks"]), "cost")
            verdict = initial
            for j, col in enumerate(("first", "second"), 1):
                if j > len(expected):
                    check(not any(row[x] for x in (col, f"n{j}", f"ref{j}")), "unpaid reply")
                    continue
                t = row[col]
                check(t == expected[j-1] and t in sites, "wrong address")
                purchased.add((k, t))
                check(observed[k, t] == (row[f"n{j}"], row[f"ref{j}"]), "reused wrong reply")
                if int(row[f"n{j}"]) > 0:
                    check(r["truth"] == "PENETRATION", "false witness")
                    verdict = "REJECT"
            check(verdict == row["final"], "unverified decision")
            count = group[method]
            count["rows"] += 1
            count["blocks"] += len(expected)
            count[r["truth"]+"/"+verdict] += 1
            count["corrected"] += int(r["truth"] == "PENETRATION" and initial == "PASS"
                                      and verdict == "REJECT")
            panel_traces[k][method] = (verdict, expected)
    check(len(panel_traces) == 1008 and all(set(v) == ARMS for v in panel_traces.values()), "scope")
    check(purchased == {(int(r["request"]), r["site"]) for r in bills if r["counterfactual"] == "1"},
          "purchase accounting")
    check(purchased | coverage == set(observed), "unexplained read")
    pair = defaultdict(Counter)
    for data in panel_traces.values():
        if data["center"][0] != "PASS":
            continue
        for model in MODELS:
            p, q, g = (data[k] for k in ("post/"+model, "frozen/"+model, "center_old"))
            counts = pair[model]
            counts["center_miss"] += 1
            counts["all_post_repair"] += int(p[0] == "REJECT")
            counts["all_fixed_repair"] += int(q[0] == "REJECT")
            counts["unpaired"] += int(len(q[1]) == 1)
            if len(q[1]) == 2:
                counts["paired"] += 1
                counts["post"] += int(p[0] == "REJECT")
                counts["fixed"] += int(q[0] == "REJECT")
                counts["old"] += int(g[0] == "REJECT")
                counts["changed"] += int(p[1][-1] != q[1][-1])
                counts["gain"] += int(p[0] != q[0] and p[0] == "REJECT")
                counts["loss"] += int(p[0] != q[0] and q[0] == "REJECT")
    report = json.loads((folder/"summary.json").read_bytes())
    check(report == dict(arms=group, second=pair, original_purchases=paid,
                         unique_original=len(coverage)), "mismatched totals")
    tree = json.loads((folder/"tree.json").read_bytes())
    for mode, allowed, rejected in [("stop", "0", "0"), ("greedy", "0", "1/5"),
                                    ("fixed", "2/5", "0"), ("adaptive", "4/5", "0")]:
        t = tree[f"1/2/{mode}"]
        check((t["passed"], t["rejected"]) == (allowed, rejected), "finite law")
    print(f"Verified {len(group)} arms x {len(panel_traces)} requests. "
          f"{len(coverage)} unique historical charges and {len(purchased)} unique replay reads.")


if __name__ == "__main__":
    verify(Path(sys.argv[1]))

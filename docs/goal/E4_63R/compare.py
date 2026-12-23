"""Recompute frozen orientation contrasts on the two aligned C1 panels."""
from collections import Counter, defaultdict
import gzip
import json
import csv
import numpy as np

from physical_recount import ROOT, DATA, C, D, read, sha

OLD = ROOT.parent/"E4_63/data"
MODES = ("AV", "Context", "plain", "shift", "other")


def scores(path, addresses, old):
    z = {k: np.full((10584, 6), np.nan) for k in MODES}
    with gzip.open(path, "rt") as stream:
        for r in csv.DictReader(stream):
            if old and r["domain"] != "new":
                continue
            n, fold = int(r["case"]), int(r["fold"])
            assert np.isnan(z["AV"][n, fold])
            for k in z:
                z[k][n, fold] = float(r[k])
    means = {}
    for k, v in z.items():
        assert np.isfinite(v).all()
        free = np.exp(-np.logaddexp(0., v))
        prob = 1-free.reshape(-1, 3, 6).cumprod(1).reshape(-1, 6)
        ref = np.array([float(r["p_"+k]) for r in addresses])
        assert np.max(abs(prob.mean(1)-ref)) < 1e-8
        means[k] = (v.mean(1), ref)
    return means


def describe(x):
    return dict(n=len(x), mean=float(x.mean()), median=float(np.median(x)),
                positive=int((x > 0).sum()), zero=int((x == 0).sum()), negative=int((x < 0).sum()))


def difference(left, right):
    return dict(old=describe(left), reverse=describe(right),
                stable=describe((left+right)/2), changing=describe((left-right)/2),
                flip=int((left*right < 0).sum()))


def contrast(rows, label, new, old):
    matches = defaultdict(dict)
    quartets = defaultdict(dict)
    for i in rows:
        r = label[i]
        key = tuple(r[k] for k in ("angle", "approach", "view", "radius", "other", "length"))
        s = int(r["side"])
        d = round(100*(float(r["length"])-float(r["first"])))
        if d in (0, 8):
            quartets[key][s, d] = i
        group = "NEAR" if d == 8 else r["truth"]
        pairs = matches[key+(r["first"], group)]
        assert s not in pairs
        pairs[s] = i
    assert 2*len(matches) == len(rows)
    sets = defaultdict(list)
    for key, pair in matches.items():
        sets[key[-1]].append([pair[0], pair[1]])
    ix = np.array([[g[0, 0], g[0, 8], g[1, 0], g[1, 8]] for g in quartets.values()])
    assert len(ix)*14 == len(rows)
    out = {}
    for k in MODES:
        a, b = old[k][0], new[k][0]
        out[k] = rec = {}
        for tag, pair in sets.items():
            i, j = np.array(pair).T
            rec[tag] = difference(a[i]-a[j], b[i]-b[j])
        for name, z in (("old", a), ("reverse", b)):
            c0, p0, c1, p1 = z[ix.T]
            rec[name] = dict(same=describe(np.r_[p0-c0, p1-c1]), p0_c1=describe(p0-c1),
                              p1_c0=describe(p1-c0), margin0=describe(p0-c0), margin1=describe(p1-c1))
    return out


def risk(idx, env, arm):
    y = np.array([env[n]["truth"] == "PENETRATION" for n in idx])
    report = dict(n=len(idx), danger=int(y.sum()))
    for k in MODES:
        p = arm[k][1][idx]
        report[k] = dict(brier=float(np.mean((p-y)**2)), high=int((p >= .99).sum()),
                         missed=int(((p < .5) & y).sum()), false=int(((p >= .5) & ~y).sum()))
    return report


def compute():
    receipt = json.loads((DATA/"s63re_receipt.json").read_bytes())
    for k, file in (("hy", "s63rhy"), ("physics", "s63rph"), ("input", "s63rp")):
        assert receipt[k] == sha(DATA/(file+"_receipt.json"))
    for file, value in receipt["files"].items():
        assert sha(DATA/file) == value
    env = read(C/"environment.csv")
    phys, gap = read(DATA/"physical.csv"), read(DATA/"gaps.csv")
    old = scores(OLD/"terms.csv.gz", read(D/"addresses.csv"), True)
    adr = read(DATA/"addresses.csv")
    new = scores(DATA/"terms.csv.gz", adr, False)
    groups, conditions, retrieval = defaultdict(list), defaultdict(list), defaultdict(Counter)
    for n, (o, r, g, p) in enumerate(zip(env, phys, gap, adr, strict=True)):
        assert r["case"] == p["case"] == g["case"] == str(n)
        v, s, truth = o["view"], o["side"], o["truth"]
        split = "missing" if v == "missing" else "observed"
        event = truth
        if truth == "PENETRATION":
            event = "REPEAT" if n%3 and env[n-1]["truth"] == truth else "FIRST"
        for k in {"all", split, v+"/"+s, split+"/"+s, split+"/"+s+"/"+event, split+"/"+event,
                  split+"/"+event+"/"+o["length"], v+"/"+s+"/"+event}:
            groups[k].append(n)
        if v != "missing":
            for k in (v, "observed", v+"/"+o["angle"]+"/"+o["approach"]):
                conditions[k].append(n)
        if truth != "PENETRATION":
            continue
        was, now = (o["decision"] == "PASS"), (r["decision"] == "PASS")
        keys = ["danger/"+r["decision"]]
        if was:
            keys.append("original_errors")
        if now:
            keys.extend(["reverse_errors", "reverse_errors/"+s, "reverse_errors/"+v,
                         "no_depth" if r["raw"] == "-1" else "has_depth"])
        for k in keys:
            c = retrieval[k]
            c["n"] += 1
            c["alerts"] += int(new["AV"][1][n] >= .5)
            c["unavailable"] += int(p["eligible"] == "0")
            for name in ("rep", "rgb", "AV", "plain", "other", "shift", "trajectory", "free_AV"):
                field = (r if name in ("rep", "rgb") else g)[name+"_gap"]
                c[name] += int(bool(field) and float(field) < -.001)
    return dict(old={k: risk(ids, env, old) for k, ids in groups.items()},
                reverse={k: risk(ids, env, new) for k, ids in groups.items()},
                retrieval=retrieval,
                paired={k: contrast(ids, env, new, old) for k, ids in conditions.items()})


if __name__ == "__main__":
    print(json.dumps(compute(), sort_keys=True, indent=2, allow_nan=False))

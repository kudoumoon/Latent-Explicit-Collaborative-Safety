"""Public recomputation of A1, A2 and B1, using Python and NumPy."""
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT/"data"
C = ROOT.parent/"E4_61C/data"
D = ROOT.parent/"E4_62/data"
MODES = ("AV", "Context", "plain", "shift", "other")


def read(file):
    with file.open(newline="") as stream:
        return list(csv.DictReader(stream))


def check_files():
    for tag in ("s63a", "s63b"):
        meta = json.loads((DATA/(tag+"_receipt.json")).read_bytes())
        for name, digest in meta["files"].items():
            assert hashlib.sha256((DATA/name).read_bytes()).hexdigest() == digest


def timeline():
    data = read(DATA/"timeline.csv")
    with gzip.open(C/"histories.jsonl.gz") as stream:
        history = [json.loads(line) for line in stream]
    assert len(data) == 252
    counters = defaultdict(Counter)
    for r in data:
        i, side, t = int(r["case"]), int(r["side"]), int(r["lost"])
        pixels = np.array(history[i//6]["counts"])[:, side]
        for k in ("all", "side"+r["side"], r["view"], "tick"+r["lost"],
                  "lastRGB"+r["rgb"], "lastDepth"+r["depth"],
                  "rgb_lag"+str(int(r["rgb"])-t), "continues"+str(int(r["rgb"]) > t)):
            c = counters[k]
            c["n"] += 1
            c["next"] += int(t == int(r["kept"])+1 == int(r["raw"])+1)
            c["rgb_at"] += int(pixels[t, 1] > 0)
            c["rgb_pixels_min"] = min(c.get("rgb_pixels_min", 832*480), int(pixels[t, 1]))
            c["rgb_pixels_max"] = max(c["rgb_pixels_max"], int(pixels[t, 1]))
            c["depth_at"] += int(pixels[t, 0] > 0)
            c["rgb_after"] += int(int(r["rgb"]) > t)
            c["before_removal"] += int(t < 7)
            c["av_hit"] += int(float(r["av_gap"]) < -.001)
            c["same_rep"] += int(r["rep"] == r["removed_rep"] and r["rep_gap"] == r["removed_gap"])
            c["rgb_stale_hit"] += int(float(r["removed_rgb"]) < -.001)
    return counters


def matrix():
    old, env, new = read(C/"prediction.csv"), read(C/"environment.csv"), read(D/"addresses.csv")
    refs = dict(old=old, new=new)
    with gzip.open(DATA/"terms.csv.gz", "rt") as f:
        reader = csv.DictReader(f)
        keys = reader.fieldnames[3:]
        values = {d: {k: np.full((len(ref), 1 if d == "old" else 6), np.nan)
                      for k in keys} for d, ref in refs.items()}
        for r in reader:
            domain, i, fold = r["domain"], int(r["case"]), int(r["fold"])
            col = 0 if domain == "old" else fold
            if domain == "old":
                assert fold == int(old[i]["fold"])
            dest = values[domain]
            assert np.isnan(dest["AV"][i, col])
            for k in keys:
                dest[k][i, col] = float(r[k])
    for domain, a in values.items():
        ref = refs[domain]
        assert all(np.isfinite(x).all() for x in a.values())
        assert np.max(abs(a["AV"]-a["direct"]-a["via"]-a["bias"])) < 1.e-10
        for k in MODES:
            z = a[k]
            a["seg_"+k] = np.exp(-np.logaddexp(0., -z))
            free = np.exp(-np.logaddexp(0., z))
            p = 1-np.cumprod(free.reshape(-1, 3, z.shape[1]), axis=1).reshape(z.shape)
            a["cum_"+k] = p
            if domain == "new" or k in ("Context", "AV"):
                for f in range(z.shape[1]):
                    field = k if domain == "old" else f"fold{f}_"+k
                    assert np.max(abs(p[:, f]-[float(r[field]) for r in ref])) < 1.e-8
    return old, env, values


def states(rows, old):
    y = [("PENETRATION" if int(r["block"]) else "FREE") if old else r["truth"] for r in rows]
    return np.array([("REPEAT" if i%3 and y[i-1] == v else "FIRST") if v == "PENETRATION"
                     else v for i, v in enumerate(y)])


def stats(arrays, labels, ids):
    r = dict(n=len(ids))
    y = np.isin(labels[ids], ["FIRST", "REPEAT"])
    valid = labels[ids] != "REPEAT"
    for k in MODES:
        p, q = arrays["cum_"+k], arrays["seg_"+k]
        cumulative = p[ids]
        now = q[ids]
        high = cumulative >= .5
        prior = (ids%3 > 0) & (p[ids-1] >= .5)
        active = now >= .5
        first = high & ~prior
        r[k] = dict(brier=float(np.mean((cumulative-y)**2)), alarms=int(high.sum()),
                    missed=int((~high & y).sum()), false=int((high & ~y).sum()),
                    saturated=int((cumulative >= .99).sum()), segment_high=int(active.sum()),
                    segment_saturated=int((now >= .99).sum()), prior=int(prior.sum()),
                    fresh=int((first & active).sum()), accumulation=int((first & ~active).sum()),
                    prior_only=int((prior & ~active).sum()), at_risk=int(valid.sum()),
                    hazard_brier=float(np.mean((now[valid]-y[valid])**2)) if valid.any() else None,
                    mean_logit=float(arrays[k][ids].mean()))
        assert r[k]["alarms"] == r[k]["fresh"]+r[k]["prior"]+r[k]["accumulation"]
    for k in ("norm_h", "rms_av", "direct", "via", "bias"):
        r[k] = float(arrays[k][ids].mean())
    z = arrays["AV"][ids]
    r["mean_abs_local_delta"] = float(abs(z-arrays["plain"][ids]).mean())
    r["av_plain_flips"] = int(((arrays["cum_AV"][ids] >= .5) !=
                               (arrays["cum_plain"][ids] >= .5)).sum())
    return r


def analyze(rows, domain, values):
    old = domain == "old"
    labels = states(rows, old)
    groups = defaultdict(list)
    for i, r in enumerate(rows):
        split = "old" if old else "missing" if r["view"] == "missing" else "observed"
        for key in ("all", split, split+"/"+labels[i], split+"/"+str(i%3),
                    split+"/"+labels[i]+"/"+str(i%3)):
            groups[key].append(i)
        if not old:
            groups[split+"/side"+r["side"]+"/"+labels[i]].append(i)
            if split == "observed":
                groups["layout/"+r["angle"]+"/"+r["approach"]].append(i)
    means = {k: v.mean(1) for k, v in values.items()}
    result = {k: stats(means, labels, np.asarray(ids)) for k, ids in groups.items()}
    for f in range(6):
        if old:
            ids = np.array([i for i, r in enumerate(rows) if int(r["fold"]) == f])
            result["fold"+str(f)] = stats(means, labels, ids)
        else:
            result["fold"+str(f)] = stats({k: v[:, f] for k, v in values.items()}, labels,
                                          np.array(groups["observed"]))
    firsts = {}
    for mode in MODES:
        alarms = means["cum_"+mode].reshape(-1, 3) >= .5
        firsts[mode] = Counter(str(int(np.argmax(r))) if r.any() else "none" for r in alarms)
    result["first_alarm"] = firsts
    return result


def positions(env):
    locked, verified = read(DATA/"locked.csv"), read(DATA/"verified.csv")
    old = read(D/"addresses.csv")
    controls = read(D/"gaps.csv")
    geom = {int(r["case"]): r for r in read(D/"physical.csv") if r["removed"] == "0"}
    counts = defaultdict(Counter)
    for i, (r, a, v, g) in enumerate(zip(env, locked, verified, controls, strict=True)):
        assert a["case"] == v["case"] == str(i) and a["peak"] == old[i]["AV"]
        assert (a["peak"] == "-1") == (a["current"] == "-1")
        if r["truth"] != "PENETRATION":
            continue
        for k in (r["decision"], r["decision"]+"/side"+r["side"], r["decision"]+"/"+r["length"],
                  r["decision"]+"/"+r["angle"]+"/"+r["approach"]):
            c = counts[k]
            c["n"] += 1
            c["unavailable"] += int(a["peak"] == "-1")
            c["address_change"] += int(a["peak"] != a["current"])
            hit = {m: int(v[m] != "" and float(v[m]) < -.001) for m in ("current", "peak")}
            c.update(hit)
            c["gained"] += hit["current"]*(1-hit["peak"])
            c["lost"] += hit["peak"]*(1-hit["current"])
            for m in ("plain", "trajectory", "shift", "other", "rep", "rgb"):
                gap = (geom[i] if m in ("rep", "rgb") else g)[m+"_gap"]
                c[m] += int(gap != "" and float(gap) < -.001)
    return counts


def paired(env, values):
    groups = defaultdict(list)
    means = {k: v.mean(1) for k, v in values.items()}
    addr = read(D/"addresses.csv")
    output = read(DATA/"dispersion.csv")
    assert len(output) == 36*2*2*7*3
    coverage = np.zeros((len(env), 2), int)
    for row in output:
        start, step = int(row["origin"]), int(row["stride"])
        idx = start + step*np.arange(7)
        target = int(row["target"])
        coverage[idx, target] += 1
        r = env[start]
        moving, fixed = ("first", "other") if target else ("other", "first")
        assert [float(env[j][moving]) for j in idx] == [.32, .4, .52, .6, .72, .8, 1.1]
        for k in ("side", "length", "radius", "angle", "approach", "view", fixed):
            assert all(env[j][k] == r[k] for j in idx)
        assert len({env[j]["truth"] for j in idx}) == (3 if target else 1)
        desc = dict(h=float(row["h"]), pair=float(row["pair"]))
        for k in MODES:
            for what in (k, "cum_"+k):
                z = means[what][idx]
                desc[what+"_span"] = float(np.ptp(z))
                desc[what+"_near_far"] = float(z[0]-z[-1])
            risk = means["cum_"+k][idx]
            desc[k+"_flips"] = int(risk.min() < .5 <= risk.max())
        for key in ("AV", "plain", "trajectory", "free_AV", "free_plain", "free_trajectory"):
            tiles = {addr[j][key] for j in idx}
            desc[key+"_change"] = int(len(tiles) > 1)
            desc[key+"_change_valid"] = int(len(tiles) > 1 and "-1" not in tiles)
            desc[key+"_all_valid"] = int("-1" not in tiles)
        split = "missing" if r["view"] == "missing" else "observed"
        key = split+("/target" if target else "/distractor")
        for item in (key, key+"/side"+r["side"], key+"/"+r["angle"]+"/"+r["approach"],
                     key+"/"+r["length"]):
            groups[item].append(desc)
        if not target:
            groups[key+"/"+r["truth"]].append(desc)
    assert (coverage == 1).all()
    result = {}
    for key, rows in groups.items():
        result[key] = dict(n=len(rows))
        for var, example in rows[0].items():
            total = sum(r[var] for r in rows)
            result[key][var] = total if isinstance(example, int) else total/len(rows)
    return result


def sides(env, values):
    """Descriptive pairing within the approved direction analysis. No feature changes."""
    groups = defaultdict(dict)
    for i, r in enumerate(env):
        if r["view"] == "missing":
            continue
        key = tuple(r[k] for k in ("angle", "approach", "view", "radius", "first", "other",
                                   "length", "truth"))
        assert r["side"] not in groups[key]
        groups[key][r["side"]] = i
    by = defaultdict(list)
    for key, v in groups.items():
        assert sorted(v) == ["0", "1"]
        for k in (key[-1], key[-1]+"/"+key[2], key[-1]+"/"+key[0]+"/"+key[1],
                  key[-1]+"/"+key[3], key[-1]+"/"+key[6]):
            by[k].append([v["0"], v["1"]])
    res = {}
    for k, pairs in by.items():
        idx = np.array(pairs)
        out = dict(n=len(pairs))
        for name in MODES:
            p = values["cum_"+name][idx].mean(2) >= .5
            out[name] = Counter(str(int(x))+str(int(y)) for x, y in p)
        for name in ("AV", "Context", "norm_h", "rms_av", "direct", "via", "plain"):
            t = values[name][idx].mean(2)
            out["mean_"+name] = t.mean(0).tolist()
        res[k] = out
    return res


def main():
    check_files()
    old, env, v = matrix()
    report = dict(old=analyze(old, "old", v["old"]), new=analyze(env, "new", v["new"]),
                  sides=sides(env, v["new"]), position=positions(env), paired=paired(env, v["new"]), timeline=timeline())
    print(json.dumps(report, allow_nan=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

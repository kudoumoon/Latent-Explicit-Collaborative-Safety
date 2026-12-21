"""Recount the public E4.55 results. Uses Python 3.10+ and NumPy, no model imports."""
import csv
import hashlib
from itertools import product
import json
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parent/"data"
MAIN = "offset_c"
BASE = "b33"
SHIFTS = ("offset_reverse", "offset_shift", "frozen_reverse", "frozen_shift")
METHODS = ("action", BASE, "thin", "thin_a", "thin_g", "thin_r", "thin_c", "full_a",
           "full_g", "full_c", MAIN, "offset_g", "offset_a", *SHIFTS, "vae", "vae_align",
           "current", "rgb", "rgb_exact", "prediction", "offset_rgb", "offset_vae")
PANELS = ("old", "warp", "uniform")
AXES = ("U", "V")
ENDS = (.4, .6, .8)


def require(value, reason):
    if not value:
        raise ValueError(reason)


def same(x, y):
    np.testing.assert_allclose(np.asarray(x, float), np.asarray(y, float),
                               rtol=2e-10, atol=3e-13)


def verify():
    files = set()
    for line in (DATA/"SHA256SUMS").read_text().splitlines():
        pin, name = line.split("  ")
        require(name not in files and name == Path(name).name, "manifest path")
        require(hashlib.sha256((DATA/name).read_bytes()).hexdigest() == pin, name)
        files.add(name)
    require(files == {p.name for p in DATA.glob("*.csv")}, "inventory")


def read(file):
    with (DATA/(file+".csv")).open(newline="") as stream:
        return list(csv.DictReader(stream))


def index(rows, *keys):
    data = {tuple(r[f] for f in keys): r for r in rows}
    require(len(data) == len(rows), "duplicate " + str(keys))
    return data


def layout_keys(p):
    start = 454101 if p == "old" else 455101
    return [str(i) for i in range(start, start+24)]


def public_arrays():
    paths = read("scores")
    units = ("panel", "layout", "state", "path", "end_m")
    ix = index(paths, *units)
    effects = index(read("effects"), *units)
    require(len(ix) == 3888 and ix.keys() == effects.keys(), "raw data shape")
    states = ["".join(k) for k in product("UVX", repeat=2)]
    rows = []
    for panel in PANELS:
        for number, state, path, j in product(layout_keys(panel), states, AXES, range(3)):
            key = (panel, number, state, path, str(ENDS[j]))
            r, log = ix[key], effects[key]
            first = state.index(path)+1 if path in state else 3
            require(int(r["target"]) == first and int(r["block"]) == (first <= j), "truth")
            rows.append(r)
    # Check the signed decomposition in logit space on each segment.
    z = lambda k: np.array([float(r[k]) for r in paths])
    u = lambda k: np.array([float(effects[tuple(r[x] for x in units)][k]) for r in paths])
    logit = lambda k: np.log(z(k))-np.log1p(-z(k))
    same(logit(BASE), u("base"))
    same(logit("thin_a")-logit(BASE), u("total"))
    same(u("total"), u("kernel")+u("coefficient"))
    same(u("total"), u("down")+u("add_low"))
    same(u("down"), logit("thin")-logit(BASE))
    same(u("add_full"), logit("full_a")-logit(BASE))
    same(u("interaction"), u("add_low")-u("add_full"))
    same(u("offset"), logit(MAIN)-logit(BASE))
    return {k: np.array([float(r[k]) for r in rows]).reshape(3, 24, 9, 2, 3)
            for k in (*METHODS, "block", "target")}


def reconstruct(x):
    require(((x >= 0) & (x <= 1)).all(), "hazard range")
    a, b, c = np.moveaxis(x, -1, 0)
    remainder = (1-a)*(1-b)*(1-c)
    mass = np.stack((a, (1-a)*b, (1-a)*(1-b)*c, remainder), -1)
    risk = np.stack((1-(1-a), 1-(1-a)*(1-b), 1-remainder), -1)
    return risk, risk >= .5, mass.argmax(-1)


def cases(raw):
    truth = raw["block"].astype(bool)
    rates = index(read("rates"), "panel", "method", "end_m")
    events = index(read("events"), "panel", "method", "actual")
    saved = index(read("pairs"), "panel", "method", "layout", "path")
    vectors, counts, calls = {}, {}, {}
    for name in METHODS:
        if name == "prediction":
            risk, alarm, event = 1-raw[name], raw[name] < .8, None
        else:
            risk, alarm, event = reconstruct(raw[name])
        calls[name] = alarm
        for k, p in enumerate(PANELS):
            for j, end in enumerate(ENDS):
                y = truth[k, ..., j]
                x = alarm[k, ..., j]
                row = rates[p, name, str(end)]
                vals = [y.size, y.sum(), (~y).sum(), (y & ~x).sum(), (x & ~y).sum(),
                        np.mean((risk[k, ..., j]-y)**2)]
                same(vals, [row[t] for t in ("n", "block", "free", "false_safe",
                                              "false_block", "brier")])
            if event is not None:
                t = raw["target"][k, ..., 0]
                for a in range(4):
                    rec = events[p, name, str(a)]
                    expected = np.bincount(event[k][t == a], minlength=4)
                    same(expected, [rec[f"pred_{i}"] for i in range(4)])
                counts[p, name, "event"] = int((event[k] == t).sum())
            # State grid is ordered U,V,X by U,V,X. Each candidate defines its own six cells.
            stats = []
            for b, q in enumerate(AXES):
                v = risk[k, :, :, b, 1].reshape(24, 3, 3)
                f = alarm[k, :, :, b, 1].reshape(24, 3, 3)
                a, c = f[:, b, 2], f[:, b, 1-b]
                u, w = v[:, b, 2], v[:, b, 1-b]
                neg = np.array([(r, s) for r, s in product(range(3), repeat=2) if b not in (r, s)])
                row, col = neg.T
                margin = np.minimum(u, w)-v[:, row, col].max(1)
                m = dict(double=a & c, lost=a & ~c, gained=~a & c, neither=~a & ~c,
                         positive=margin > 0, margin=margin, absolute=abs(w-u),
                         nine=np.all(alarm[k, :, :, b, 1] == truth[k, :, :, b, 1], axis=1),
                         clean=a & c & ~np.any(f[:, row, col], 1))
                stats.append(m)
                s = [saved[p, name, number, q] for number in layout_keys(p)]
                for field in m:
                    same(m[field], [r[field] for r in s])
                for field, r, j in (("qX", b, 2), ("qr", b, 1-b), ("qq", b, b),
                                     ("Xq", 2, b), ("rq", 1-b, b), ("XX", 2, 2),
                                     ("Xr", 2, 1-b), ("rX", 1-b, 2), ("rr", 1-b, 1-b)):
                    same(v[:, r, j], [val[field] for val in s])
            for key in stats[0]:
                z = np.array([s[key] for s in stats]).mean(0)
                vectors[p, name, key] = z
                if key in ("double", "nine"):
                    counts[p, name, key] = int(z.sum()*2)
    for name in METHODS:
        for ref in (BASE, "thin_a"):
            better = (calls[name] == truth) & (calls[ref] != truth)
            worse = (calls[name] != truth) & (calls[ref] == truth)
            for k, p in enumerate(PANELS):
                for j, end in enumerate(ENDS):
                    r = rates[p, name, str(end)]
                    same((better[k, ..., j].sum(), worse[k, ..., j].sum()),
                         (r["fix_"+ref], r["harm_"+ref]))
    return vectors, counts, rates

def intervals(vectors):
    raw = read("decoder")
    for p in PANELS:
        for k in ("zero", "b33_c", "b33_reverse", "b33_shift", "vae_c", "vae_reverse", "vae_shift"):
            x = np.array([float(r[k]) for r in raw if r["panel"] == p])
            require(x.shape == (1296,), "decoder row count")
            vectors[p, k, "mse"] = x.reshape(24, 54).mean(1)
    rows = read("intervals")
    ix = index(rows, "panel", "left", "right", "metric")
    require(len(ix) == 3*(8*(25+24)+13)+8*26, "interval count")
    sample = np.random.Generator(np.random.PCG64(455)).integers(24, size=(10000, 24))
    weights = np.stack([np.bincount(row, minlength=24) for row in sample])/24.

    def delta(panel, name, key):
        if panel == "warp-uniform":
            return vectors["warp", name, key]-vectors["uniform", name, key]
        return vectors[panel, name, key]

    for start in range(0, len(rows), 48):
        group = rows[start:start+48]
        chunk = []
        for r in group:
            x = delta(r["panel"], r["left"], r["metric"])
            if r["right"]:
                x = x-delta(r["panel"], r["right"], r["metric"])
            chunk.append(x)
        draws = weights @ np.stack(chunk, axis=1)
        lo, hi = np.quantile(draws, [.025, .975], axis=0)
        same(np.mean(chunk, 1), [r["estimate"] for r in group])
        same(lo, [r["lo"] for r in group])
        same(hi, [r["hi"] for r in group])
    return ix


def check_ue():
    table = read("ue_by_map")
    require(len(table) == 4*2*len(METHODS)*2*2, "UE map rows")
    parts = index(read("ue_regression"), "map", "subset", "method")
    require(len(parts) == 4*5*len(METHODS), "UE subset coverage")
    maps = index(table, "map", "family", "method", "label", "end_m")
    for m, name in product(("1", "2", "3", "4"), METHODS):
        data = maps[m, "A", name, "body", "0.92"]
        all_rows, old, keep, miss, block = [parts[m, k, name] for k in
                                           ("all", "old_error", "old_correct", "old_miss",
                                            "old_reject")]
        for col in ("n", "block", "false_safe", "false_block", "sum_risk", "sum_brier"):
            same(all_rows[col], float(old[col])+float(keep[col]))
            same(old[col], float(miss[col])+float(block[col]))
            if col.startswith("sum_"):
                same(all_rows[col], 24*float(data[{"sum_brier": "brier",
                                                    "sum_risk": "mean_risk"}[col]]))
            else:
                same(all_rows[col], data[col])
        same([data["n"], data["block"], data["free"]], [24, 12, 12])
        same(int(old["n"])-int(old["false_safe"])-int(old["false_block"]), data["fix_thin_a"])
        same(int(keep["false_safe"])+int(keep["false_block"]), data["harm_thin_a"])
    for row in read("ue_changes"):
        for prefix in ("sum_", "toward_long_truth_"):
            z = lambda k: float(row[prefix+k])
            same(z("total"), z("kernel")+z("coefficient"))
            same(z("total"), z("down")+z("add_low"))
            same(z("interaction"), z("add_low")-z("add_full"))
    results = {}
    for k in (BASE, MAIN, "thin_a"):
        x = [r for r in table if r["label"] == "body" and r["method"] == k]
        full = [r for r in x if r["family"] == "A" and r["end_m"] == "0.92"]
        results[k] = {field: sum(int(r[field]) for r in full) for field in
                      ("false_safe", "false_block", "fix_thin_a", "harm_thin_a")}
        results[k]["other_errors"] = sum(int(r["false_safe"])+int(r["false_block"])
                                         for r in x if r not in full)
    same([results["thin_a"]["false_safe"], results["thin_a"]["false_block"]], [14, 6])
    return results


def run():
    verify()
    vectors, counts, rates = cases(public_arrays())
    ci = intervals(vectors)
    ue = check_ue()
    eq = [r for r in read("equivalence") if r["panel"] == "warp"]
    require(len(eq) == 4, "control coverage")
    different = all(max(float(r[key]) for key in ("train", "cross", "diagonal")) >= 1e-9
                    for r in eq)
    for r in read("covariance"):
        same(sum(float(r[k]) for k in ("g", "c", "cross")), 1)
    lower = lambda name, key: float(ci["warp", MAIN, name, key]["lo"])
    local = min(lower(BASE, k) for k in ("double", "margin")) > 0
    temporal = local and different and min(lower(k, "margin") for k in ("offset_g", *SHIFTS)) > 0
    retain = all(counts[p, MAIN, k] >= counts[p, BASE, k] for p in PANELS[1:]
                 for k in ("nine", "event"))
    coverage = all(int(rates[p, MAIN, str(e)][k]) <= int(rates[p, BASE, str(e)][k])
                   for p in PANELS[1:] for e in ENDS for k in ("false_safe", "false_block"))
    preserved = all(ue[MAIN][k] == 0 for k in ("false_safe", "false_block", "other_errors"))
    print(json.dumps(dict(methods=len(METHODS), histories=648, intervals=len(ci),
                          warp={k: {key: counts["warp", k, key] for key in ("double", "nine", "event")}
                                for k in (BASE, MAIN, "thin_a")}, ue=ue,
                          local=local, temporal=temporal, preserve_nine_and_event=retain,
                          no_new_net_errors=coverage, ue_preserved=preserved,
                          eligible=bool(temporal and retain and coverage and preserved)), indent=2))


if __name__ == "__main__":
    run()

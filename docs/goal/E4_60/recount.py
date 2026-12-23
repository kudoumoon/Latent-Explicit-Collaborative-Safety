"""Reconstruct statistics from the public case tables. Standard library + NumPy."""
import csv
from pathlib import Path
import hashlib
import itertools
import json
import numpy as np

DATA = Path(__file__).resolve().parent/"data"
ARMS = "JRLWX"
METHODS = list(ARMS) + ["V", "C", "VL", "VJ", "VW", "VX"]


def read(file):
    with (DATA/file).open() as f:
        return list(csv.DictReader(f))


def validate():
    for name in ("train", "verify"):
        pin = json.loads((DATA/(name+".json")).read_text())
        for file, digest in pin["files"].items():
            if file.endswith((".json", ".csv")):
                assert hashlib.sha256((DATA/file).read_bytes()).hexdigest() == digest
    assert pin["train"] == hashlib.sha256((DATA/"train.json").read_bytes()).hexdigest()
    fits = json.loads((DATA/"fits.json").read_text())
    assert sorted((x["model"], x["fold"]) for x in fits) == sorted(itertools.product("RLWX", range(6)))
    assert all(len(x["losses"]) == 12 and np.isfinite(x["losses"]).all() for x in fits)
    cases = read("cases.csv")
    seen = set()
    rows = read("../../E4_59/data/cases.csv")
    for r, raw, locked, old in zip(cases, read("selection.csv"), read("locked.csv"), rows, strict=True):
        for src in raw, locked:
            assert all(r[k] == v for k, v in src.items())
        for k in "uid panel layout state path end_m fold block onset v3".split():
            assert r[k] == old[k]
        seen.add((r["uid"], r["path"], r["end_m"]))
        a, s, d = r["path"], r["state"], float(r["end_m"])
        event = .6 if a == s[0] else .8 if a == s[1] else 1.
        assert (int(r["block"]), int(r["onset"])) == (d >= event, d == event)
        assert int(r["fold"]) == (int(r["layout"])-455101) % 6
        assert r["J_tile"] == old["WP_tile"] and abs(float(r["J_z"])-float(old["WP_z"])) < 1e-10
        assert r["direct"] == old["direct_tile"]
        assert abs(float(r["direct_gap"])-float(old["direct_gap"])) < 1e-10
        assert abs(float(r["J_tile_gap"])-float(old["WP_gap"])) < 1e-10
        for m in METHODS:
            j = int(r[m+"_alt"])
            g = r[m+"_alt_gap"]
            if j == -1:
                assert m in ("V", "C") and not g
            else:
                assert j in range(300) and j//100 != int(r["direct"])//100
                assert np.isfinite(float(g)) and float(g) >= float(r["best_alt"])-1e-10
        for m in "LJWX":
            use_v = r["V_stored"] != "" and float(r["V_stored"]) < -.001
            key = "V" if use_v else m
            assert r["V"+m+"_alt"] == r[key+"_alt"] and r["V"+m+"_alt_gap"] == r[key+"_alt_gap"]
    assert len(seen) == len(cases) == 2592
    return cases


def main():
    cases = validate()

    def col(k, cast=float):
        return np.array([cast(r[k]) for r in cases])

    def hit(k):
        return np.array([bool(r[k]) and float(r[k]) < -.001 for r in cases])

    y, onset, idx = col("block", int) == 1, col("onset", int) == 1, col("layout", int)-455101
    warp = col("panel", str) == "warp"
    assert y.sum() == 768 and onset.sum() == 480 and (hit("direct_gap") == y).all()
    draw = np.random.default_rng(460).integers(24, size=(10000, 24))

    def paired(delta, scale=1.):
        d = np.bincount(idx, weights=delta, minlength=24)/scale
        return dict(mean=float(d.mean()), wins=int((d > 0).sum()), losses=int((d < 0).sum()),
                    ci=np.percentile(d[draw].mean(1), [2.5, 97.5]).tolist())

    def compare(a, b, subset):
        gained, lost = subset & a & ~b, subset & b & ~a
        return dict(gained=int(gained.sum()), lost=int(lost.sum()),
                    interval=paired(gained.astype(float)-lost) if subset.any() else None)

    prob = {m: np.exp(-np.logaddexp(0., -col(m+"_z"))) for m in "JR"}
    prob["B"] = col("B")
    loc = {m: hit(m+"_tile_gap") for m in ARMS}
    alt = {m: hit(m+"_alt_gap") for m in METHODS}
    avail, stored = hit("best_alt"), hit("V_stored")
    residual = onset & avail & ~stored
    def stats(h):
        return dict(first=int((onset & h).sum()), warp_first=int((onset & warp & h).sum()),
                    uniform_first=int((onset & ~warp & h).sum()), unsafe=int((y & h).sum()),
                    safe=int((~y & h).sum()), residual=int((residual & h).sum()))

    risk, mse = {}, {}
    for m, p in prob.items():
        alert = p >= .5
        mse[m] = (p-y)**2
        risk[m] = dict(brier=float(mse[m].mean()), missed=int((y & ~alert).sum()),
                       missed_first=int((onset & ~alert).sum()), false_alarm=int((~y & alert).sum()),
                       alerts=int(alert.sum()), reversals=int((np.diff(p.reshape(-1, 3), axis=1)<0).sum()))
    k = risk["J"]["alerts"]
    gated = {}
    for m, p in prob.items():
        order = np.argsort(-p, kind="stable")
        equal = np.zeros(len(p), dtype=bool)
        equal[order[:k]] = True
        for s in "JL":
            gated[m+s] = dict(threshold=stats(loc[s] & (p >= .5)), matched=stats(loc[s] & equal),
                              silent_first=int((onset & loc[s] & (p < .5)).sum()),
                              cutoff=float(p[order[k-1]]), cutoff_ties=int((p == p[order[k-1]]).sum()))
    views = {}
    for m in ["J", "L", "VL"]:
        var = m+("_tile" if m != "VL" else "_alt")
        a, b = col("direct", int), col(var, int)
        both = onset & hit(var+"_gap") & hit("direct_gap")
        describe = dict(same_tile=int((onset & (a == b)).sum()),
                        same_slot=int((onset & (a//100 == b//100)).sum()),
                        same_slot_col_diff_row=int((onset & (a//100 == b//100) & (a%10 == b%10)
                                                   & (a != b)).sum()),
                        both=int(both.sum()), both_cross_slot=int((both & (a//100 != b//100)).sum()))
        def sub(k):
            return np.array([float(r[k]) for ok, r in zip(both, cases) if ok])
        def dist(x):
            return np.percentile(x, [0, 25, 50, 75, 100]).tolist() if len(x) else []
        if both.any():
            tick = sub(m+"_tick")
            assert np.array_equal((tick-1)//4, b[both]//100)
            same = sub(m+"_obj") == sub("ref_obj")
            deg = np.array([float(r[m+"_deg"]) for ok, r in zip(both, cases) if ok and r[m+"_deg"]])
            orig = np.array([float(r[m+"_stored_deg"]) for ok, r in zip(both, cases)
                             if ok and r[m+"_stored_deg"]])
            assert len(deg) == same.sum()
            describe.update(same_post=int(same.sum()), same_frame=int((tick == sub("ref_tick")).sum()),
                            frame_delta=dist(abs(tick-sub("ref_tick"))), baseline_m=dist(sub(m+"_base")),
                            point_distance_m=dist(sub(m+"_dist")), degrees=dist(deg), stored_deg=dist(orig),
                            same_center=int((sub(m+"_base") < 1e-9).sum()),
                            stored_ge10=int((orig >= 10).sum()),
                            angle_counts={str(t): int((deg >= t).sum()) for t in (5, 10, 20)})
        views[m] = describe
    costs = read("index_cost.csv")
    assert len(costs) == 432 and {r["uid"] for r in cases} == {r["uid"] for r in costs}
    # Descriptive follow-ups to the primary audit, never used for selection.
    ja, ra = (prob[m] >= .5 for m in "JR")
    extra = dict(column_stored=stats(hit("C_stored")), no_v_first=int((onset & (col("V_alt",int)<0)).sum()),
                 no_v_unsafe=int((y & (col("V_alt",int)<0)).sum()),
                 new_alerts=int((ra & ~ja).sum()), newly_missed=int((y & ja & ~ra).sum()),
                 removed_false_alarms=int((~y & ja & ~ra).sum()))
    result = dict(descriptive=extra, risk=risk, brier_gain=paired(mse["J"]-mse["R"], 108),
                  natural={m: stats(a) for m, a in loc.items()}, gated=gated, views=views,
                  split={m: compare(loc["L"], loc[m], onset) for m in "JRWX"},
                  ceiling=stats(avail), stored=stats(stored), residual=int(residual.sum()),
                  alt={m: stats(a) for m, a in alt.items()},
                  alternative={m: compare(alt["VL"], alt[m], onset) for m in METHODS if m != "VL"},
                  no_source={m: int((col(m+"_alt", int) == -1).sum()) for m in "VC"},
                  v3={k: int((col("v3", str) == k).sum()) for k in ("PASS", "REJECT", "UNKNOWN")},
                  index_bytes=sorted({int(r["column_bytes"]) for r in costs}),
                  mean_index_ms=float(np.mean([float(r["seconds"]) for r in costs])*1000))
    print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    main()

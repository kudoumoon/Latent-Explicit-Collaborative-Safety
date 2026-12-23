"""Public E4.59 audit. No project, model, or GPU imports."""
from pathlib import Path
import hashlib
import itertools
import csv
import json
import numpy as np

DATA = Path(__file__).resolve().parent/"data"
HEADS = "W WP G GM GS GP GR swap roll".split()
METHODS = HEADS+["direct", "mass"]


def read(name):
    with (DATA/name).open() as f:
        return list(csv.DictReader(f))


def main():
    receipt = json.loads((DATA/"done.json").read_text())
    for file, pin in receipt["files"].items():
        if file != "weights.pt":
            assert hashlib.sha256((DATA/file).read_bytes()).hexdigest() == pin
    fits = json.loads((DATA/"fits.json").read_text())
    assert sorted((f["name"], f["fold"]) for f in fits) == sorted(itertools.product(HEADS[:7], range(6)))
    assert all(len(f["losses"]) == 12 and np.isfinite(f["losses"]).all() for f in fits)
    cases, chosen = read("cases.csv"), read("selected.csv")
    assert len(cases) == len(chosen) == 2592
    seen = set()
    for r, pred in zip(cases, chosen):
        assert all(r[k] == v for k, v in pred.items())
        p, i, s, a, d = r["panel"], int(r["layout"]), r["state"], r["path"], float(r["end_m"])
        assert p in ("warp", "uniform") and 455101 <= i <= 455124 and a in ("U", "V")
        assert len(s) == 2 and set(s) <= set("UVX") and d in (.4, .6, .8)
        assert r["uid"] == hashlib.sha256(f"seg/453/e455/{p}/{i}-{s}".encode()).hexdigest()[:24]
        assert int(r["fold"]) == (i-455101) % 6
        first = .6 if s[0] == a else .8 if s[1] == a else 1.
        assert int(r["block"]) == (d >= first) and int(r["onset"]) == (d == first)
        assert r["v3"] in ("PASS", "REJECT", "UNKNOWN")
        assert float(r["full"]) <= float(r["budget"])+1e-10
        for m in METHODS:
            tile = int(r[m+"_tile"])
            if m == "direct" and tile == -1:
                assert r[m+"_gap"] == ""
            else:
                assert 0 <= tile < 300 and float(r[m+"_gap"]) >= float(r["budget"])-1e-10
        seen.add((p, i, s, a, d))
    assert len(seen) == 2592
    costs = read("cost.csv")
    assert len(costs) == 432 and {r["uid"] for r in costs} == {r["uid"] for r in cases}

    def col(k, cast=float):
        return np.array([cast(r[k]) for r in cases])

    y, first = col("block").astype(bool), col("onset").astype(bool)
    assert (int(y.sum()), int(first.sum())) == (768, 480)
    early = first.reshape(-1, 3)[:, 2, None] & (np.arange(3)[None, :] == 1)
    early = early.ravel()
    assert early.sum() == 192
    v3 = col("v3", str)
    passed, undecided, refused = [v3 == t for t in ("PASS", "UNKNOWN", "REJECT")]
    available = col("budget") < -.001
    target = y & available & ~refused
    layout = col("layout", int)-455101
    warp = col("panel", str) == "warp"
    hits = {m: np.array([r[m+"_gap"] != "" and float(r[m+"_gap"]) < -.001
                         for r in cases]) for m in METHODS}
    hit_sets = dict(primary=target, recover_pass=target & passed, recover_unknown=target & undecided,
                    rejected=y & refused, unsafe=y, onset=first, safe=~y, full=col("full") < -.001,
                    recoverable=available & y, warp=y & warp, uniform=y & ~warp,
                    primary_warp=warp & target, primary_uniform=(~warp) & target)

    def confusion(reject):
        return {name: dict(unsafe=int((mask & y).sum()), safe=int((mask & ~y).sum()))
                for name, mask in [("PASS", passed & ~reject), ("UNKNOWN", undecided & ~reject),
                                   ("REJECT", refused | reject)]}

    data = dict(v3=confusion(refused), denominators={k: int(v.sum()) for k, v in hit_sets.items()},
                direct_unavailable=int((col("direct_tile") == -1).sum()), methods={}, paired={},
                costs=dict(mean_bytes=float(np.mean([int(r["payload"]) for r in costs])),
                           sensor_bytes=int(costs[0]["sensor_bytes"]),
                           mean_v3_ms=float(np.mean([float(r["v3_ns"]) for r in costs])/1e6)))
    errors = {}
    for m, h in hits.items():
        scores = dict(hits={k: int((h & v).sum()) for k, v in hit_sets.items()},
                      decisions=confusion(h), corrected=int((y & passed & h).sum()),
                      harmed=int((~y & ~refused & h).sum()))
        if m in HEADS:
            z = col(m+"_z")
            assert np.isfinite(z).all()
            prob = np.exp(-np.logaddexp(0., -z))
            a = z >= 0.
            errors[m] = (prob-y)**2
            scores["risk"] = dict(brier=float(errors[m].mean()), miss=int((y & ~a).sum()),
                                  onset_miss=int((first & ~a).sum()), false_alarm=int((~y & a).sum()),
                                  early=int((early & a).sum()),
                                  reversals=int((np.diff(prob.reshape(-1, 3), axis=1) < 0).sum()))
        data["methods"][m] = scores
    draw = np.random.default_rng(459).integers(24, size=(10000, 24))

    def interval(x):
        return dict(mean=float(x.mean()), ci=np.percentile(x[draw].mean(1), [2.5, 97.5]).tolist(),
                    wins=int((x > 0).sum()), losses=int((x < 0).sum()))

    for m, ctrl in [("GP", k) for k in METHODS if k != "GP"] + [("WP", "W")]:
        d = {}
        for scope in ["primary", "unsafe", "onset"]:
            ix = hit_sets[scope]
            gain = ix & hits[m] & ~hits[ctrl]
            harm = ix & ~hits[m] & hits[ctrl]
            diff = np.bincount(layout, weights=gain.astype(float)-harm, minlength=24)
            d[scope] = dict(fix=int(gain.sum()), harm=int(harm.sum()),
                            by_layout=interval(diff) if ix.any() else None)
        if ctrl in HEADS:
            mse = np.bincount(layout, weights=errors[ctrl]-errors[m])/108
            d["brier_gain"] = interval(mse)
        data["paired"][m+"-"+ctrl] = d
    print(json.dumps(data, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    main()

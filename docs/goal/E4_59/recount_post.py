"""Recount the post hoc WP controls separately from the primary analysis."""
import csv
import json
import hashlib
import itertools
import numpy as np
from recount import DATA, read

POST = DATA.parent / "post"
NAMES = "WM WS WR native diff plus minus WP swapWP rollWP xxWP".split()


def table(name):
    with (POST/name).open() as f:
        return list(csv.DictReader(f))


def main():
    receipt = json.loads((POST/"done.json").read_text())
    assert receipt["parent"] == hashlib.sha256((DATA/"done.json").read_bytes()).hexdigest()
    for file, pin in receipt["files"].items():
        if file != "weights.pt":
            assert hashlib.sha256((POST/file).read_bytes()).hexdigest() == pin
    fits = json.loads((POST/"fits.json").read_text())
    assert sorted((f["name"], f["fold"]) for f in fits) == sorted(itertools.product(NAMES[:7], range(6)))
    assert all(len(f["losses"]) == 12 and np.isfinite(f["losses"]).all() for f in fits)
    cases = table("cases.csv")
    original = read("cases.csv")
    assert len(cases) == len(original) == 2592
    for r, pred, old in zip(cases, table("selected.csv"), original, strict=True):
        assert all(r[k] == v for k, v in pred.items())
        assert all(r[k] == old[k] for k in "uid layout state path panel end_m block onset fold WP_tile".split())
        assert abs(float(r["WP_z"])-float(old["WP_z"])) < 1e-10 and r["WP_gap"] == old["WP_gap"]
        if r["state"] == "XX":
            assert r["xxWP_tile"] == r["WP_tile"] and abs(float(r["xxWP_z"])-float(r["WP_z"])) < 1e-10
        for m in NAMES:
            assert int(r[m+"_tile"]) in range(300)
            assert float(r[m+"_gap"]) >= float(old["budget"])-1e-10
        for suffix in ("tile", "gap", "z"):
            r["W_"+suffix] = old["W_"+suffix]

    def col(name):
        return np.array([float(r[name]) for r in cases])

    layout = col("layout").astype(int)-455101
    y = col("block").astype(bool)
    onset = col("onset").astype(bool)
    not_xx = np.array([r["state"] != "XX" for r in cases])
    assert (int(y.sum()), int(onset.sum()), int(not_xx.sum())) == (768, 480, 2304)
    draw = np.random.default_rng(459).integers(24, size=(10000, 24))

    def pair(d):
        sums = np.bincount(layout, weights=d, minlength=24)
        return dict(mean=float(sums.mean()), wins=int((sums > 0).sum()), losses=int((sums < 0).sum()),
                    ci=np.percentile(sums[draw].mean(1), [2.5, 97.5]).tolist())

    stats, hits, errors = {}, {}, {}
    for m in NAMES+["W"]:
        z = col(m+"_z")
        assert np.isfinite(z).all()
        errors[m] = (np.exp(-np.logaddexp(0., -z))-y)**2
        h = hits[m] = col(m+"_gap") < -.001
        stats[m] = dict(brier=float(errors[m].mean()), unsafe=int((y & h).sum()),
                        onset=int((onset & h).sum()), misses=int(((z < 0) & y).sum()),
                        false_alarm=int(((z >= 0) & ~y).sum()), safe_hit=int((~y & h).sum()),
                        tiles_changed=int((col(m+"_tile") != col("WP_tile")).sum()))
    contrasts = {}
    for a, b in [("WP", m) for m in stats if m != "WP"]+[("native", m) for m in ("plus", "minus")]:
        mask = not_xx if b == "xxWP" else np.ones_like(y)
        result = dict(brier_gain=pair(np.where(mask, errors[b]-errors[a], 0.)/(mask.sum()/24)))
        for tag, part in [("first", onset), ("all", y)]:
            better = part & hits[a] & ~hits[b]
            worse = part & ~hits[a] & hits[b]
            result[tag] = dict(fix=int(better.sum()), harm=int(worse.sum()),
                               interval=pair(better.astype(float)-worse))
        contrasts[a+"-"+b] = result
    print(json.dumps(dict(scores=stats, paired=contrasts), sort_keys=True, indent=2, allow_nan=False))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions")
    main()

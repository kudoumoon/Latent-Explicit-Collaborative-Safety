"""Validate the published out-of-fold predictions independently. Python + NumPy."""
import csv
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
MODELS = "P Q W avg wrong B BP BQ Bwrong".split()
READS = MODELS + ["BPswap", "BPmean", "Pswap"]
PANELS = ["warp", "uniform"]
LAYOUTS = list(range(455101, 455125))
STATES = ["".join(x) for x in itertools.product("UVX", repeat=2)]
ENDS = [.4, .6, .8]


def read(file):
    result = {}
    with file.open(newline="") as stream:
        for r in csv.DictReader(stream):
            if r["panel"] in PANELS:
                k = r["panel"], int(r["layout"]), r["state"], r["path"], float(r["end_m"])
                assert k not in result
                result[k] = r
    return result


def main():
    assert __debug__
    receipt = json.loads((DATA / "done.json").read_text())
    for name in ("predictions.csv", "fits.json"):
        assert hashlib.sha256((DATA / name).read_bytes()).hexdigest() == receipt["files"][name]
    fits = json.loads((DATA / "fits.json").read_text())
    assert len(fits) == 54 and all(f["status"] == 0 for f in fits)
    assert {(f["model"], f["fold"]) for f in fits} == set(itertools.product(MODELS, range(6)))
    rows = read(DATA / "predictions.csv")
    keys = list(itertools.product(PANELS, LAYOUTS, STATES, "UV", ENDS))
    old = read(HERE.parent / "E4_57/data/endpoints.csv")
    origin = read(HERE.parent / "E4_55/data/scores.csv")
    assert set(rows) == set(keys) == set(old) == set(origin)
    for k in keys:
        panel, layout, state, path, end = k
        event = .6 if state[0] == path else .8 if state[1] == path else 1.
        r = rows[k]
        assert int(r["fold"]) == LAYOUTS.index(layout) % 6
        assert int(r["at_risk"]) == (end <= event)
        assert int(r["onset"]) == (end == event)
        assert int(r["block"]) == (end >= event)
        assert float(r["old"]) == float(old[k]["original"])
        assert float(r["npw"]) == 1-float(origin[k]["prediction"])
        assert int(r["npw_alarm"]) == (float(origin[k]["prediction"]) < .8)

    def col(name):
        return np.array([float(rows[k][name]) for k in keys]).reshape(2, 24, 9, 2, 3)

    y = col("block").astype(bool)
    onset = col("onset").astype(bool)
    early = np.zeros_like(y)
    early[..., 1] = onset[..., 2]
    assert [int(x.sum()) for x in (y, onset, early)] == [768, 480, 192]
    stats, errors, alarms = {}, {}, {}
    for m in READS + ["old", "npw"]:
        r = col(m)
        assert ((r >= 0) & (r <= 1)).all()
        if m in READS:
            hazard_log = np.logaddexp(0., col(m+"_logit"))
            assert np.isfinite(hazard_log).all()
            assert np.max(abs(r+np.expm1(-hazard_log.cumsum(-1)))) < 1.e-12
        a = alarms[m] = r >= .5 if m != "npw" else col("npw_alarm").astype(bool)
        sq = (r-y)**2
        errors[m] = sq.mean(axis=(0, 2, 3, 4))
        stats[m] = dict(brier=float(sq.mean()))
        for i, panel in enumerate(PANELS):
            stats[m][panel] = dict(brier=float(sq[i].mean()), miss=int((~a[i] & y[i]).sum()),
                                   onset_miss=int((~a[i] & onset[i]).sum()),
                                   false_alarm=int((a[i] & ~y[i]).sum()),
                                   early=int((a[i] & early[i]).sum()))
    assert np.array_equal(col("Pswap"), col("P")[:, :, :, ::-1])
    idx = np.random.default_rng(458).integers(24, size=(10000, 24))
    comparisons = {}
    for m, controls in [("P", ["Q", "wrong", "avg", "W"]),
                        ("BP", ["B", "BQ", "Bwrong", "BPswap", "BPmean"])]:
        for c in controls:
            d = errors[c]-errors[m]
            ci = np.percentile(d[idx].mean(1), [2.5, 97.5])
            item = dict(gain=float(d.mean()), ci=ci.tolist(), improved=int((d > 0).sum()))
            for name, mask in [("unsafe", y), ("safe", ~y), ("early", early)]:
                prev, now = alarms[c] != y, alarms[m] != y
                item[name] = dict(fixed=int((mask & prev & ~now).sum()),
                                  harmed=int((mask & ~prev & now).sum()))
            comparisons[c+"-"+m] = item
    contrasts = {}
    for m in READS:
        for tag, states, j in [("near", ("UV", "VU"), 1), ("far", ("XU", "XV"), 2)]:
            z = col(m+"_logit")
            delta = np.stack([z[:, :, STATES.index(s), k, j]-z[:, :, STATES.index(s), 1-k, j]
                              for k, s in enumerate(states)], axis=-1)
            contrasts[m+"_"+tag] = dict(mean=float(delta.mean()), positive=int((delta > 0).sum()),
                                         n=int(delta.size))
    print(json.dumps(dict(scores=stats, paired=comparisons, logit_contrasts=contrasts),
                     indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Recount requires assertions")
    main()

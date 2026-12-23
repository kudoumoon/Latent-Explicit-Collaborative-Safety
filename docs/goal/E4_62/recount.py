"""Public recount. The addresses are fixed before the depth check is run."""
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT/"data"
C1 = ROOT.parent/"E4_61C/data"
HEADS = ("Context", "AV", "shift", "other", "plain")
CANDIDATES = ("AV", "shift", "other", "plain", "trajectory")
CONTROLS = ("rep", "bound", "random", "rgb")
ALL = (*CONTROLS, *CANDIDATES, *("free_"+k for k in CANDIDATES), "fixed", "rotated")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def group(rows, *keys):
    g = defaultdict(list)
    for r in rows:
        g["/".join(r[k] for k in keys)].append(r)
    return dict(sorted(g.items()))


def hit(row, key):
    v = row[key+"_gap"]
    return v != "" and float(v) < -.001


def counts(rows, methods):
    return dict(n=len(rows), histories=len({int(r["case"])//6 for r in rows}),
                eligible=sum(int(r["admissible"]) > 0 for r in rows),
                delayed=sum(int(r["delayed"]) for r in rows),
                requests={k: sum(r[k+"_gap"] != "" for r in rows) for k in methods},
                hits={k: sum(hit(r, k) for r in rows) for k in methods})


def load():
    old = read(C1/"environment.csv")
    assert sha(C1/"environment.csv") == "44d7eefc5220044b2b7cfeceaaa4f8e859f780649f1b9914c7d3a4545adc36c3"
    pin = json.loads((DATA/"s62phys_receipt.json").read_text())
    assert sha(DATA/"physical.csv") == pin["table"]
    static, dynamic = [], {}
    for r in read(DATA/"physical.csv"):
        n = int(r["case"])
        o = old[n]
        assert int(o["history"]) == n//6 and int(o["side"]) == (n%6)//3
        assert float(o["length"]) == (.4, .6, .8)[n%3]
        assert int(r["bytes"]) % 40 == 0 and 0 <= int(r["bytes"]) <= 6000
        assert all((r[k+"_gap"] == "") == (r[k] == "-1") for k in CONTROLS)
        if r["removed"] == "0":
            assert n == len(static) and r["v3"] == o["decision"]
            static.append(dict(**o, **r))
        else:
            assert r["removed"] == "1" and n not in dynamic
            dynamic[n] = r
    assert len(static) == 10584 and len(dynamic) == 7056
    assert set(dynamic) == {int(r["case"]) for r in static if r["view"] != "missing"}
    return static, dynamic


def failures(static):
    return [r for r in static if r["v3"] == "PASS" and r["truth"] == "PENETRATION"]


def physics(static, dynamic):
    rows = list(dynamic.values())
    errors = failures(static)
    assert len(errors) == 252
    with gzip.open(C1/"histories.jsonl.gz") as stream:
        trace = stream.read()
    assert hashlib.sha256(trace).hexdigest() == "b414eefb551fd799093d04b0a52e03d590ad887884b98af487ed1744fb1fc378"
    records = [json.loads(x) for x in trace.splitlines()]
    paired, changed = [], []
    for r in errors:
        n = int(r["case"])
        v = dynamic[n]
        paired.append(v)
        pixels = np.asarray(records[n//6]["counts"])[7:, int(r["side"])]
        changed.append([v["new_rgb"], v["new_depth"], str(int(pixels[:, 1].sum() > 0)),
                        str(int(pixels[:, 0].sum() > 0))])
    return dict(static={k: counts(v, CONTROLS) for k, v in group(static, "truth", "v3").items()},
                max_bytes=[max(int(r["bytes"]) for r in q) for q in (static, rows)],
                matched=counts(paired, CONTROLS), paired_pass=sum(r["v3"] == "PASS" for r in paired),
                matched_identical=sum(r["rep"] == v["rep"] and r["rep_gap"] == v["rep_gap"]
                                      for r, v in zip(errors, paired, strict=True)),
                matched_visibility=Counter("/".join(t) for t in changed),
                rep_delay_differences=sum(int(r["delayed"]) != hit(r, "rep") for r in static+rows),
                removal={k: counts(v, CONTROLS) for k, v in group(rows, "v3").items()},
                changes={k: counts(v, CONTROLS) for k, v in group(rows, "new_rgb", "new_depth", "v3").items()})


def risk(rows):
    danger = np.array([r["truth"] == "PENETRATION" for r in rows])
    result = dict(n=len(rows), dangerous=int(danger.sum()))
    for method in HEADS:
        p = np.array([float(r["p_"+method]) for r in rows])
        alarm = p >= .5
        with_location = np.array([hit(r, "AV") for r in rows])
        result[method] = dict(brier=float(((p-danger)**2).mean()), mean=float(p.mean()),
                              alerts=int(alarm.sum()), missed=int((danger & ~alarm).sum()),
                              false=int((~danger & alarm).sum()),
                              av_hit_on_miss=int((with_location & danger & ~alarm).sum()))
    return result


def compare(rows, baseline):
    a = np.array([hit(r, "AV") for r in rows])
    b = np.array([hit(r, baseline) for r in rows])
    return dict(gained=int((a & ~b).sum()), lost=int((b & ~a).sum()),
                tied=int((a == b).sum()), delta=int(a.sum())-int(b.sum()))


def diagnostic(visible, errors):
    """Post hoc, after locking outputs. Vary the other post at fixed target and action."""
    keys = ("angle", "approach", "view", "side", "radius", "first", "length")
    missed = [r for r in errors if not hit(r, "AV")]
    out = dict(plain_address_changes=sum(r["AV"] != r["plain"] for r in errors),
               plain_alarm_changes=sum((float(r["p_AV"]) >= .5) != (float(r["p_plain"]) >= .5)
                                       for r in errors),
               missed_cases=[int(r["case"]) for r in missed],
               miss_histories=len({r["history"] for r in missed}),
               misses={k: Counter(r[k] for r in missed) for k in ("side", "length", "view")},
               error_sides=Counter(r["side"] for r in errors))
    result = {}
    for truth, rows in group(visible, "truth").items():
        groups = list(group(rows, *keys).values())
        assert all(len(g) == 7 and len({r["other_distance"] for r in g}) == 7 for g in groups)
        stats = dict(groups=len(groups))
        for method in HEADS:
            scores = np.array([[float(r["p_"+method]) for r in g] for g in groups])
            stats[method] = dict(flip=int(((scores.min(1) < .5) & (scores.max(1) >= .5)).sum()),
                                 mean_range=float(np.ptp(scores, axis=1).mean()))
        result[truth] = stats
    out["vary_other"] = result
    out["error_groups"] = [dict(cases=[int(r["case"]) for r in g],
                                hits=sum(hit(r, "AV") for r in g))
                           for g in group(errors, *keys).values()]
    masks = {r["case"]: r for r in read(DATA/"primary_masks.csv")}
    assert set(masks) == {r["case"] for r in errors}
    matched = defaultdict(list)
    for r in errors:
        pair = masks[r["case"]]
        allowed, witness = (np.unpackbits(np.frombuffer(bytes.fromhex(pair[k]), dtype=np.uint8))
                            for k in ("allowed", "witness"))
        assert allowed[300:].sum() == 0 and np.all(witness <= allowed)
        assert allowed.sum() == int(r["admissible"])
        for k in (*CANDIDATES, *CONTROLS):
            tile = int(r[k])
            assert allowed[tile] and bool(witness[tile]) == hit(r, k)
        matched[(*(r[k] for k in keys), pair["allowed"], pair["witness"])].append(r)
    out["matched_sets"] = [dict(cases=[int(r["case"]) for r in g],
                                hits=sum(hit(r, "AV") for r in g)) for g in matched.values()]
    return out


def joint(static):
    addresses, results = read(DATA/"addresses.csv"), read(DATA/"gaps.csv")
    assert len({r["source"] for r in addresses}) == 1182
    for i, (r, p, v) in enumerate(zip(static, addresses, results, strict=True)):
        assert int(p["case"]) == int(v["case"]) == i and p["eligible"] == r["admissible"]
        assert i%6 == 0 or p["source"] == addresses[i-1]["source"]
        for k in HEADS:
            folds = np.array([float(p[f"fold{f}_"+k]) for f in range(6)])
            assert np.all((0 <= folds) & (folds <= 1)) and abs(folds.mean()-float(p["p_"+k])) < 1e-12
        for k in CANDIDATES:
            assert (p[k] == "-1") == (p["eligible"] == "0")
            for m in (k, "free_"+k):
                assert -1 <= int(p[m]) < 300 and (p[m] == "-1") == (v[m+"_gap"] == "")
                assert v[m+"_gap"] == "" or np.isfinite(float(v[m+"_gap"]))
                assert r["truth"] == "PENETRATION" or not hit(v, m)
        r["other_distance"] = r.pop("other")
        assert not (r.keys() & p.keys() - {"case"})
        r.update(p)
        r.update(v)
    errors = failures(static)
    visible = [r for r in static if r["view"] != "missing"]
    active = [r for r in static if r["v3"] == "PASS"]
    results = dict(risk=risk(static), visible=risk(visible), errors=risk(errors),
                   primary=counts(errors, ALL), active=counts(active, ALL),
                   by_group={k: counts(g, ALL) for k, g in group(errors, "angle", "approach").items()},
                   by_truth={k: risk(g) for k, g in group(static, "truth", "view").items()},
                   by_view={k: risk(g) for k, g in group(static, "view").items()},
                   by_error_group={k: risk(g) for k, g in group(errors, "angle", "approach").items()},
                   by_decision={k: risk(g) for k, g in group(static, "truth", "v3").items()},
                   by_length={k: risk(g) for k, g in group(visible, "length").items()},
                   by_state={k: counts(g, ALL) for k, g in group(static, "truth", "v3").items()},
                   contrasts={k: compare(errors, k) for k in ALL},
                   empty_window=sum(int(r["segment_support"]) == 0 for r in static))
    results["posthoc"] = diagnostic(visible, errors)
    results["decisions"] = {}
    for k in ALL:
        matrix = Counter()
        for r in static:
            status = "REVIEW" if r["v3"] == "PASS" and hit(r, k) else r["v3"]
            matrix[r["truth"]+"/"+status] += 1
        results["decisions"][k] = matrix
    return results


if __name__ == "__main__":
    observed, removed = load()
    report = dict(physical=physics(observed, removed))
    if sys.argv[1:] != ["--physics"]:
        report["transfer"] = joint(observed)
    print(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2))

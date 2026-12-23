"""Public E4.61-C descriptive recount. Run with Python 3.10+ and NumPy."""
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT/"data"
OLD = ROOT.parent/"E4_61/data"


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def hit(r, key):
    return r[key] != "" and float(r[key]) < -.001


def group(rows, keys):
    groups = defaultdict(list)
    for r in rows:
        groups["/".join(r[k] for k in keys)].append(r)
    return dict(sorted(groups.items()))


def environment():
    rows = read(DATA/"environment.csv")
    with gzip.open(DATA/"histories.jsonl.gz") as stream:
        raw = stream.read()
    receipt = json.loads((DATA/"s61cenv_receipt.json").read_text())
    assert hashlib.sha256(raw).hexdigest() == receipt["files"]["histories.jsonl"]
    trace = [json.loads(v) for v in raw.splitlines()]
    assert len(rows) == 10584 and len(trace) == 1764
    for n, r in enumerate(rows):
        assert n//6 == int(r["history"]) == trace[n//6]["number"]
        margin = float(r["first"])-float(r["length"])
        assert r["truth"] == ("PENETRATION" if margin < 0 else "FREE" if margin > 0 else "CONTACT")
    vis = {}
    for t in trace:
        a, b, c, v, e = t["settings"]
        vis.setdefault((a, b, tuple(c), tuple(e)), {})[v] = np.asarray(t["counts"])
    reduced = np.sum([(p["occlusion"] < p["turn"]).any(0) for p in vis.values()], axis=0)
    danger = [r for r in rows if r["truth"] == "PENETRATION"]
    wrong = [r for r in danger if r["decision"] == "PASS"]
    target = [r for r in danger if r["decision"] != "REJECT" and hit(r, "history_gap")]

    def rates(g):
        x, y = [[hit(r, k+"_gap") for r in g] for k in ("fixed", "rotated")]
        return dict(n=len(g), histories=len({r["history"] for r in g}),
                    fixed=sum(x), rotated=sum(y), both=sum(a and b for a, b in zip(x, y)),
                    neither=sum(not (a or b) for a, b in zip(x, y)),
                    stored=[sum(hit(r, k+"_stored") for r in g) for k in ("fixed", "rotated")],
                    witnessed=sum(hit(r, "history_gap") for r in g))
    return dict(matrix={k: dict(Counter(r["decision"] for r in g))
                        for k, g in group(rows, ["truth", "view"]).items()},
                unique=[len({t[k] for t in trace}) for k in ("depth_sha", "snapshot")],
                reduced=reduced.tolist(), danger=rates(danger), wrong=rates(wrong), primary=rates(target),
                by_radius={k: rates(g) for k, g in group(danger, ["radius", "decision"]).items()},
                by_angle={k: rates(g) for k, g in group(target, ["angle", "approach"]).items()})


def attrition():
    env = read(DATA/"environment.csv")
    loss = read(DATA/"loss.csv")
    trace = [json.loads(line) for line in gzip.open(DATA/"histories.jsonl.gz")]
    cases = {i for i, r in enumerate(env) if r["truth"] == "PENETRATION" and r["decision"] == "PASS"}
    assert {int(r["case"]) for r in loss} == cases
    endings, repeats, px = [], [], []
    for k, g in group(loss, ["case"]).items():
        r = env[int(k)]
        assert [int(t["tick"]) for t in g] == list(range(13))
        assert all(t["history"] == r["history"] for t in g)
        assert [t["old"] for t in g] == ["0"]+[t["retained"] for t in g[:-1]]
        last, = [t for t in g if t["last_loss"]]
        tick = int(last["tick"])
        assert tick == max(int(t["tick"]) for t in g if int(t["raw"])+int(t["old"]))
        assert int(last["old"]) == int(last["denied"]) > 0 and last["last_loss"] == "denied"
        assert not any(int(last[v]) for v in ("raw", "left", "expired", "joined", "retained"))
        assert r["reason"] == "sampled_free" and r["missing"] == "0"
        px.append(trace[int(r["history"])]["counts"][tick][int(r["side"])])
        assert tick == 1+max(j for j, a in enumerate(trace[int(r["history"])]["counts"])
                             if a[int(r["side"])][0])
        endings.append(last)
        repeats.append(sum(int(t["old"]) > 0 and int(t["retained"]) == 0 for t in g))
    visibility = {}
    for name, g in group([r for r in env if r["view"] != "missing"],
                         ["radius", "truth", "decision"]).items():
        count = [np.asarray(trace[int(r["history"])]["counts"])[:, int(r["side"])] for r in g]
        visibility[name] = [len(g), sum(any((c[:, 0] == 0) & (c[:, 1] > 0)) for c in count),
                            sum(any((c[:-1, 0] > 0) & (c[1:, 0] == 0) & (c[1:, 1] > 0)) for c in count),
                            sum(int(c[np.flatnonzero(c[:, 0])[-1]+1, 1] > 0) for c in count)]
    return dict(terminal=Counter(t["last_loss"] for t in endings),
                histories=len({r["history"] for r in endings}), repeats=Counter(repeats),
                tick=Counter(t["tick"] for t in endings), px_min=np.min(px, 0).tolist(),
                px_max=np.max(px, 0).tolist(), visibility=visibility,
                voxel_reduced=sum(int(t["joined"]) > int(t["surface"]) for t in loss),
                capacity_reduced=sum(int(t["surface"]) > int(t["retained"]) for t in loss))


def overlap(rows):
    choices, alt = read(OLD/"choices.csv"), read(OLD/"cross.csv")[1::2]
    assert len(choices) == 8*len(rows) and len(alt) == len(rows) == 2592
    out = {}
    for j, budget in enumerate((3000, 6000, 12000, 48000)):
        for i, (r, a, c) in enumerate(zip(rows, alt, choices[4+j::8], strict=True)):
            assert int(a["case"]) == int(c["case"]) == i and a["banned"] == c["banned"] != "-1"
            assert r["uid"] == c["uid"] and int(c["budget"]) == budget
            r.update(stored=c["stored"], column_stored=c["column_stored"],
                     rec=hit(a, "AV_indexed_gap"), window=hit(a, "Window_indexed_gap"),
                     col=hit(c, "column_gap"))
        for population in ("onset", "block"):
            g = [r for r in rows if int(r[population])]
            for method in ("stored", "column_stored"):
                miss = [r for r in g if not hit(r, method)]
                out[f"{population}/{budget}/{method}"] = record = dict(n=len(g), missing=len(miss))
                for head in ("AV", "Context", "B", "Window"):
                    record[head] = sum(float(r[head]) < .5 for r in miss)
                if budget != 6000 or method != "stored":
                    continue
                record["recheck"] = {k: sum(r[k] for r in miss) for k in ("rec", "window", "col")}
                record["both"] = sum(r["rec"] and r["col"] for r in miss)
                for keys in ([], ["path"], ["path", "end_m"], ["panel", "path", "end_m"],
                             ["layout"], ["layout", "panel", "path", "end_m"]):
                    cells = {k: [len(z), sum(not hit(r, method) for r in z),
                                 sum(float(r["AV"]) < .5 for r in z)]
                             for k, z in group(g, keys).items()}
                    record["+".join(keys) or "all"] = dict(
                        expected=sum(x*y/n for n, x, y in cells.values()),
                        opportunity=sum(x*y > 0 for _, x, y in cells.values()), cells=cells)
    return out


RESAMPLE = np.random.default_rng(461).integers(24, size=(10000, 24))


def interval(delta, layouts):
    means = np.asarray([np.mean(delta[layouts == k]) for k in range(455101, 455125)])
    assert np.isfinite(means).all()
    q = np.quantile(means[RESAMPLE].mean(1), [.025, .975])
    return [float(means.mean()), *q.tolist()]


def risks(rows, pred):
    assert len(pred) == len(rows) == 2592
    for a, b in zip(rows, pred):
        assert all(a[k] == b[k] for k in list(a)[:9])
        assert all(abs(float(a[k])-float(b[k])) < 1e-8 for k in ("Context", "AV"))
        assert a["AV_tile"] == b["AV_tile"]
    layout, y, first = [np.array([int(r[k]) for r in rows]) for k in ("layout", "block", "onset")]
    pairs = np.arange(len(rows)).reshape(-1, 2, 3)
    i, j = pairs[:, 0].ravel(), pairs[:, 1].ravel()
    mask = y[i] != y[j]
    i, j = i[mask], j[mask]
    out, losses = {}, {}
    for name in ("Context", "Single", "AtRisk", "Prefix", "Mean", "Last", "AV", "Separate", "Stop",
                 "B", "Window", "Shift", "Wrong", "Uniform", "Detached", "Risk", "Trajectory", "J", "R"):
        p = np.array([float(b[name] if name in b else a[name]) for a, b in zip(rows, pred)])
        assert np.isfinite(p).all() and np.all((p >= 0) & (p <= 1))
        loss = (p-y)**2
        losses[name] = loss
        inc = np.diff(p.reshape(-1, 3), axis=1)
        out[name] = dict(brier=float(loss.mean()), miss=int(((p < .5) & (y == 1)).sum()),
                         missed_first=int(((p < .5) & (first == 1)).sum()),
                         false_alarm=int(((p >= .5) & (y == 0)).sum()),
                         ordered=int(((p[i]-p[j])*(y[i]-y[j]) > 0).sum()),
                         reversals=int((inc < -1e-12).any(1).sum()),
                         length=loss.reshape(-1, 3).mean(0).tolist(),
                         fold=loss.reshape(2, 4, 6, -1).mean((0, 1, 3)).tolist(),
                         by_truth=[float(loss[m].mean()) for m in (y == 0, first == 1, y > first)])
        if name in ("AV", "Separate", "Stop"):
            hit_mask = np.array([int(r[name+"_hit"]) for r in pred]) == 1
            out[name].update(located=int((hit_mask & (first == 1)).sum()),
                             located_at_miss=int((hit_mask & (first == 1) & (p < .5)).sum()))
    for name in ("Separate", "Stop", "Risk", "Locate", "Window", "Uniform", "Detached"):
        proper = first == 1
        v = np.array([int(b[name+"_hit"]) if name+"_hit" in b else int(hit(a, name+"_gap"))
                      for a, b in zip(rows, pred)])
        baseline = np.array([int(r["AV_hit"]) for r in pred])
        out.setdefault(name, {}).update(located=int(v[proper].sum()),
                                        hit_minus_AV=interval((v-baseline)[proper], layout[proper]))
    for name in ("Context", "Single", "AtRisk", "Prefix", "Mean", "Last", "AV", "Separate", "Stop",
                 "B", "Window", "Shift", "Wrong", "Uniform", "Detached", "Risk"):
        for ref in ("Context", "AV"):
            out[name]["minus_"+ref] = interval(losses[name]-losses[ref], layout)
    return out


def interventions(rows, swaps):
    result = {}
    assert len({(r["case"], r["donor"]) for r in swaps}) == len(swaps)
    for v in swaps:
        i, j = int(v["case"]), int(v["donor"])
        a, b = rows[i], rows[j]
        assert all(a[k] == b[k] for k in ("panel", "layout", "path", "end_m", "fold"))
        assert [n for n in (0, 1) if a["state"][n] != b["state"][n]] == [int(v["changed"])]
        assert all(abs(float(v[k])-float(t["AV"])) < 1e-8 and v[k+"_tile"] == t["AV_tile"]
                   for t, k in ((a, "both"), (b, "neither")))
        assert hit(a, "AV_gap") == bool(int(v["both_hit"]))
        assert a["block"] == "1" and (b["block"] == "0" if v["kind"] == "flip" else
                                       a["onset"] == b["onset"] == "1")
        v.update(layout=a["layout"], onset=a["onset"], end=a["end_m"])
    for label, items in list(group(swaps, ["kind"]).items()) + list(
            group(swaps, ["kind", "onset", "end"]).items()):
        layout = np.array([int(r["layout"]) for r in items])
        keys = ("both", "context", "local", "neither")
        both, h, x, neither = [np.array([float(v[k]) for v in items]) for k in keys]
        dh = ((both-x)+(h-neither))*.5
        dx = ((both-h)+(x-neither))*.5
        assert np.allclose(dh+dx, both-neither, rtol=0, atol=1e-12)
        z = dict(n=len(items), targets=len({r["case"] for r in items}),
                 donors=len({r["donor"] for r in items}),
                 unordered=len({tuple(sorted((r["case"], r["donor"]))) for r in items}))
        for key, val in (("delta", both-neither), ("context_effect", dh),
                         ("local_effect", dx), ("interaction", both-h-x+neither),
                         ("abs_context", abs(dh)), ("abs_local", abs(dx))):
            z[key] = interval(val, layout)
        for k in keys:
            good = np.array([int(v[k+"_hit"]) for v in items])
            pos = np.array([float(v[k]) >= .5 for v in items])
            z[k] = dict(hits=int(good.sum()), alerts=int(pos.sum()),
                        same=sum(v[k+"_tile"] == v["both_tile"] for v in items),
                        hit_without_alert=int(good[~pos].sum()))
        for k in ("context", "local"):
            alert = np.array([float(v[k]) >= .5 for v in items])
            good = np.array([int(v[k+"_hit"]) for v in items])
            z[k]["alert_switches"] = int((alert != (both >= .5)).sum())
            z[k]["switch_vs_neither"] = int((alert != (neither >= .5)).sum())
            z[k]["switch_layouts"] = len(set(layout[alert != (both >= .5)]))
            z[k]["abs_change"] = float(np.mean(abs((h if k == "context" else x)-both)))
            z[k]["lost"] = sum(v["both_hit"] == "1" and v[k+"_hit"] == "0" for v in items)
            z[k]["gained"] = sum(v["both_hit"] == "0" and v[k+"_hit"] == "1" for v in items)
            z[k]["hit_loss"] = interval(np.array([int(v["both_hit"]) for v in items])-good, layout)
        result[label] = z
    return result


def main():
    old = read(OLD/"cases.csv")
    pred = read(DATA/"prediction.csv")
    result = dict(environment=environment(), attrition=attrition(), overlap=overlap(old), risks=risks(old, pred),
                  interventions=interventions(old, read(DATA/"swap.csv")))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

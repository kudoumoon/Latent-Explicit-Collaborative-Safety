"""Rebuild E4.56 from the published tables and the E4.55 scores. No model imports."""
from collections import defaultdict
from pathlib import Path
import csv
import hashlib
import json
import math
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
PRIOR = HERE.parent/"E4_55"/"data"
DATA = Path(sys.argv[1]) if __name__ == "__main__" and len(sys.argv) == 2 else HERE/"data"
PANELS = ("warp", "uniform")
LAYOUTS = range(455101, 455125)
STEPS = ("first", "middle", "last")
DIST = (.4, .6, .8)
LIMITS = {"gap_ref", "round_ref", "exchange_gap_ref", "exchange_round_ref"}
TEXT = {"panel", "before", "after", "query", "bg", "post", "move", "uid_before", "uid_after",
        "uid", "branch", "paired_query", "kind", "start_a", "start_b", "end_a", "end_b",
        "contrast", "metric"}
INT = {"segment", "index", "layout", "head", "sender", "receiver", "layer", "left", "right",
       "paired_segment", "at_risk", "y0", "y1", "positive", "negative", "n", "cells_per_layout"}
SHAS = {"effects": "a14f3f6b328eaafe0058ec62fee1386aa1f7ef33070b6c1b452061f187a11c74",
        "scores": "d22c114805f988c6c4e050e2cc378bc1122cb8edc8d679d8fa0c1e429a5b782d"}
ERRORS = defaultdict(float)


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def close(a, b, name):
    err = abs(a-b)
    require(err < 1e-7, (name, a, b))
    ERRORS[name] = max(ERRORS[name], err)


def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def load(name):
    def value(k, v):
        if k in TEXT or (k == "segment" and name == "intervals"):
            return v
        if k in INT and not (k == "head" and name == "audit"):
            return int(v)
        u = float(v)
        require(math.isfinite(u), (name, k))
        return u
    with (DATA/(name+".csv")).open(newline="") as f:
        return [{k: value(k, v) for k, v in row.items()} for row in csv.DictReader(f)]


def old():
    scores = defaultdict(dict)
    for name, pin in SHAS.items():
        file = PRIOR/(name+".csv")
        require(digest(file) == pin, "E4.55 reference changed")
        with file.open(newline="") as stream:
            for r in csv.DictReader(stream):
                if r["panel"] not in PANELS:
                    continue
                key = (r["panel"], int(r["layout"]), r["path"], r["state"])
                t = DIST.index(float(r["end_m"]))
                scores[key, t].update(r)
    require(len(scores) == 2592, "E4.55 score count")
    return scores


def link_prediction(r, table):
    panel, layout, q, t = (r[k] for k in ("panel", "layout", "query", "segment"))
    targets = []
    for side, y in (("before", "y0"), ("after", "y1")):
        key = panel, layout, q, r[side]
        line = table[key, t]
        targets.append(int(line["target"]))
        require(r[y] == int(line["block"]) == int(targets[-1] <= t), "truth mismatch")
        for suffix, model in (("", "offset_c"), ("_b", "b33")):
            logit = float(line["base"])+(0. if suffix else float(line["offset"]))
            risk = 1.-math.prod(1.-float(table[key, k][model]) for k in range(t+1))
            close(r[side+"_logit"+suffix], logit, "old logits")
            close(r[side+"_hazard"+suffix], float(line[model]), "old hazard")
            close(r[side+"_risk"+suffix], risk, "old prefix")
            require((risk >= .5) == (r[side+"_risk"+suffix] >= .5), "old alert")
    require(r["at_risk"] == int(t <= min(targets)), "at-risk mismatch")
    for name, suffix in (("total", ""), ("logit_b", "_b")):
        close(r[name], r["after_logit"+suffix]-r["before_logit"+suffix], "signed endpoint")
        x, y = (r[s+"_risk"+suffix] for s in ("before", "after"))
        u, v = (r[s+"_hazard"+suffix] for s in ("before", "after"))
        close(r["delta_risk"+suffix], y-x, "prefix change")
        close(r["delta_hazard"+suffix], v-u, "hazard change")
        close(r["delta_prefix"+suffix]+r["delta_current"+suffix], y-x, "two terms")
        close(r["delta_alert"+suffix], int(y >= .5)-int(x >= .5), "alert change")
        s0, s1 = (1.-math.prod(1.-float(table[(panel, layout, q, r[s]), k][
            "b33" if suffix else "offset_c"]) for k in range(t)) for s in ("before", "after"))
        close(r["delta_prefix"+suffix], (s1-s0)*(1.-.5*(u+v)), "earlier share")


def components(r):
    close(r["total"], r["logit_b"]+r["logit_c"], "two readers")
    close(r["total"], sum(r[k] for k in ("start", "reg", "cam", "mlp", "round")), "all layers")
    close(r["taps"], sum(r[k] for k in ("cross", "same", "pool_cross", "pool_same",
                                      "cond", "gap", "bias")), "children")
    require(abs(r["gap"]) <= r["gap_ref"]+1e-10 and
            abs(r["round"]) <= r["round_ref"]+1e-10, "absolute values")
    for group, s in (("cross", ""), ("same", "same_")):
        for k in (group, "pool_"+group):
            close(r[k], r[k+"_b"]+r[k+"_c"], "reader sum")
        for suffix in ("", "_b", "_c"):
            close(r[group+suffix], r[s+"preference"+suffix]+r[s+"value"+suffix], "D and V")
        close(r["pool_"+group], r[s+"common_weight"]+r[s+"common_value"], "common")
        close(r[s+"weight_minus_value"], r[s+"preference"]-r[s+"value"], "weight minus value")
        close(r[s+"abs_order"], abs(r[s+"order"]), "order magnitude")
        for order, sign in (("first", -1.), ("last", 1.)):
            for term, src in (("weight", "preference"), ("value", "value")):
                close(r[s+term+"_"+order], r[s+src]+sign*r[s+"order"], "order")


def prepare(pairs, old_scores):
    index, states = {}, {}
    for r in pairs:
        panel, layout, query, t, a, b = (r[k] for k in
                                        ("panel", "layout", "query", "segment", "before", "after"))
        key = panel, layout, query, t, a, b
        require(panel in PANELS and layout in LAYOUTS and query in "UV" and t in range(3)
                and key not in index and DIST[t] == r["end_m"], "edge key")
        index[key] = r
        i, = [j for j in range(2) if a[j] != b[j]]
        bg = "X" if a[1-i] == "X" else "q" if a[1-i] == query else "r"
        require(a[i] == "X" and b[i] in "UV" and r["post"] == ("near", "far")[i]
                and r["bg"] == bg and (r["move"] == "on") == (b[i] == query), "pair identity")
        for field, point in (("before", "left"), ("after", "right")):
            k = panel, layout, r[field]
            pair = (r["uid_"+field], r[point]//6)
            require(pair == states.setdefault(k, pair) and
                    r[point] % 6 == 3*"UV".index(query)+t, "frozen endpoint")
        link_prediction(r, old_scores)
        components(r)
    require(len(index) == 3456 and len(states) == len({k[0] for k in states.values()}) == 432,
            "coverage")
    require([sum(r["segment"] == t and r["at_risk"] for r in pairs) for t in range(3)]
            == [1152, 1152, 672], "eligible pairs")
    return index

def decomposition(edges, changes, switches):
    for row in changes+switches:
        key = row["panel"], row["layout"]
        q, t = row["query"], row["segment"]
        r = "UV".replace(q, "")
        if "kind" in row:
            a, b = row["before"], row["after"]
            high = edges[key+(q, t, a, b)]
            q0, t0 = row["paired_query"], row["paired_segment"]
            require((q0, t0) == ((q, 1) if row["kind"] == "distance" else (r, t)),
                    "wrong query swap")
            low = edges[key+(q0, t0, a, b)]
            require(high["bg"] == row["bg"] and high["post"] == "far" and high["move"] == "on"
                    and row["at_risk"] == high["at_risk"]*low["at_risk"], "swap eligibility")
            cut = "_window"
        else:
            low = edges[key+(q, t, "XX", "X"+q)]
            high = edges[key+(q, t, r+"X", r+q)]
            cut = "_update"
            close(row["risk_change"], high["delta_risk"]-low["delta_risk"], "interaction risk")
        for column in row:
            if not column.endswith(cut) or column.startswith("abs_"):
                continue
            k = column[:-len(cut)]
            close(row[k], high[k]-low[k], "score difference")
            close(row[k], row[column]+row[k+"_head"], "symmetric split")
        for name in ("gap_ref", "round_ref"):
            if name in row:
                close(row[name], high[name]+low[name], "numerical reference")
        for k in row:
            if k.startswith("abs_"):
                close(row[k], abs(row[k[4:]]), "interaction magnitude")
    require(len(changes) == 288 and len(switches) == 768 and sum(r["at_risk"] for r in switches) == 672,
            "valid switches")


def profiles(pairs, layers, heads, links):
    def key(r):
        return r["panel"], r["layout"], r["segment"]
    sample = defaultdict(list)
    for r in pairs:
        if r["post"] == "far" and r["move"] == "on" and r["bg"] in ("X", "r"):
            sample[key(r)].append(r)
    matrices = []
    for data, fields, width in ((layers, ("layer",), 34), (heads, ("branch", "head"), 64),
                                (links, ("branch", "receiver", "sender"), 64)):
        m = defaultdict(dict)
        for r in data:
            k = tuple(r[c] for c in fields)
            require(k not in m[key(r)], "profile duplicate")
            m[key(r)][k] = r
        require(set(m) == set(sample) and all(len(v) == width for v in m.values()), "profile count")
        matrices.append(m)
    for group, rows in sample.items():
        require(len(rows) == 4, "central pairs")
        def avg(k):
            return sum(r[k] for r in rows)/4
        by_layer, by_head, by_link = [x[group] for x in matrices]
        cur = {s: by_layer[(0,)]["input_"+s] for s in "bc"}
        close(sum(cur.values()), avg("start"), "initial")
        for l in range(34):
            r = by_layer[(l,)]
            for s in "bc":
                cur[s] += sum(r[d+"_"+s] for d in ("reg", "cam", "mlp", "round"))
                close(cur[s], r["sum_"+s], "residual trace")
        for s in "bc":
            close(cur[s], avg("logit_"+s), "cumulative endpoint")
        for name in ("reg", "cam", "mlp", "round"):
            close(sum(r[name+"_b"]+r[name+"_c"] for r in by_layer.values()), avg(name), "branch total")
        close(sum(r["condition"] for r in by_head.values()), avg("cond"), "conditions")
        for tel, short in (("cross", ""), ("same", "same_")):
            sums = defaultdict(float)
            for branch in ("27.reg", "27.cam", "33.reg", "33.cam"):
                for name in ("preference", "value", "order", "common_weight", "common_value", "common_order"):
                    total = 0.
                    for s in "bc":
                        val = sum(r[name+"_"+s] for (b, t, j), r in by_link.items()
                                  if b == branch and (t == j) == (tel == "same"))
                        sums[name+"_"+s] += val
                        total += val
                    sums[name] += total
                    if not name.startswith("common_"):
                        check = sum(by_head[branch, h][tel+"_"+name] for h in range(16))
                        close(total, check, "head and link")
            for k, val in sums.items():
                if short+k in rows[0]:
                    close(val, avg(short+k), "links and contrasts")


def summary_cells(pairs, edges, changes, switches):
    """Compute cell lists independently from their definitions."""
    by = defaultdict(list)
    for r in pairs:
        if not r["at_risk"]:
            continue
        p, l, t = r["panel"], r["layout"], r["segment"]
        a, b, q = r["before"], r["after"], r["query"]
        path, bg = r["move"], r["bg"]
        name = r["post"]+"_"+path
        by[name+"_"+bg, t, p, l].append(r)
        if bg in ("X", "r" if path == "on" else "q") and not (
                r["post"] == "far" and path == "off" and t == 2):
            by[name, t, p, l].append(r)
        if path == "on":
            alt = edges[p, l, "UV".replace(q, ""), t, a, b]
            if alt["at_risk"]:
                d = {k: r[k]+alt[k] if k in LIMITS else r[k]-alt[k] for k in r if k not in TEXT}
                by[r["post"]+"_query_"+bg, t, p, l].append(d)
    for r in changes:
        by["interaction", r["segment"], r["panel"], r["layout"]].append(r)
    for r in switches:
        if not r["at_risk"]:
            continue
        key = (r["segment"], r["panel"], r["layout"])
        if r["kind"] == "distance":
            for suffix in ("both", r["bg"]):
                by[("window_"+suffix,)+key].append(r)
        else:
            by[("path_"+r["bg"],)+key].append(r)
    return by


def verify_intervals(summary, intervals, verdict):
    rows = defaultdict(dict)
    for r in intervals:
        key = r["contrast"], r["panel"], r["segment"]
        require(r["metric"] not in rows[key], "repeated statistic")
        rows[key][r["metric"]] = r
    order = np.random.default_rng(456).integers(0, 24, (10000, 24))
    boot = np.stack([(order == i).sum(1) for i in range(24)], axis=1)/24.
    for (group, panel, name), table in rows.items():
        metrics = list(table)
        size, = set(r["cells_per_layout"] for r in table.values())
        require(all(r["n"] == 24 for r in table.values()), "bootstrap unit")
        def original(p, t):
            data = []
            for l in LAYOUTS:
                cell = summary[group, t, p, l]
                require(len(cell) == size, (group, t, p, l, size, len(cell)))
                data.append([sum(r[m] for r in cell)/size for m in metrics])
            return np.array(data)
        def minus(x, y):
            return x+np.where([k in LIMITS for k in metrics], 1., -1.)*y
        def template(p):
            if group.startswith("window_"):
                return original(p, 2)
            if name == "last-middle":
                return minus(original(p, 2), original(p, 1))
            return original(p, STEPS.index(name))
        vals = template(panel) if panel in PANELS else minus(template("warp"), template("uniform"))
        means = vals.mean(0)
        lo, hi = np.percentile(boot @ vals, [2.5, 97.5], axis=0)
        for j, r in enumerate(table.values()):
            for v, k in ((means, "estimate"), (lo, "lo"), (hi, "hi")):
                close(v[j], r[k], "layout intervals")
            for sign, k in ((1, "positive"), (-1, "negative")):
                n = (sign*vals[:, j] > 0).sum()
                require(n == r[k], (group, panel, name, r["metric"], n, r[k]))
    for p in PANELS:
        ok, resolved = True, True
        for k in ("last", "last-middle"):
            r, ref = (rows["far_on", p, k][field] for field in ("cross", "gap_ref"))
            ok &= r["lo"] > 0
            resolved &= r["estimate"] > ref["estimate"]
            print(p, k, *(round(r[j], 8) for j in ("estimate", "lo", "hi")),
                  "positive", r["positive"], "gap reference", round(ref["estimate"], 8))
        result = verdict["results"][p]
        require(result["direction"] == ok and result["exceeds_reference"] == resolved and
                result["meets_both"] == (ok and resolved), "decision mismatch")


def early_alerts(pairs):
    """Report the role of the prefix without replacing the cumulative decision rule."""
    for p in PANELS:
        sample = [r for r in pairs if r["panel"] == p and r["post"] == "far"
                  and r["move"] == "on" and r["bg"] in ("X", "r") and r["segment"] == 1]
        require(len(sample) == 96 and all(r["y0"] == r["y1"] == 0 for r in sample), "0.6 m truth")
        for suffix, name in (("_b", "b33"), ("", "offset_c")):
            alert = [r for r in sample if r["after_risk"+suffix] >= .5]
            alone = sum(r["after_hazard"+suffix] >= .5 for r in alert)
            print(p, name, "early alerts / 96", len(alert), "middle >= .5", alone,
                  "cross only with prefix", len(alert)-alone)


def main():
    lines = (DATA/"SHA256SUMS").read_text().splitlines()
    for line in lines:
        pin, name = line.split()
        require(Path(name).name == name and digest(DATA/name) == pin, "checksum "+name)
    info = json.loads((DATA/"verdict.json").read_text())
    fields = {"pairs", "interactions", "switches", "layers", "links", "heads", "intervals", "audit"}
    require(set(info["counts"]) == fields and {n.split()[1] for n in lines} ==
            {k+".csv" for k in fields} | {"verdict.json"}, "table census")
    tables = {k: load(k) for k in sorted(fields)}
    require(all(len(tables[k]) == info["counts"][k] for k in fields), "row counts")
    check = tables["audit"]
    require(len(set(r["uid"] for r in check)) == 432 and len(check) == 432, "native coverage")
    for row in check:
        require(max(row[k] for k in ("endpoint", "closure")) < 1e-8 and row["marginal"] < 1e-9
                and max(row[k] for k in ("head", "av", "projected")) < .05, "native errors")
    data, changes, switches = (tables[k] for k in ("pairs", "interactions", "switches"))
    edges = prepare(data, old())
    early_alerts(data)
    decomposition(edges, changes, switches)
    profiles(data, tables["layers"], tables["heads"], tables["links"])
    summary = summary_cells(data, edges, changes, switches)
    verify_intervals(summary, tables["intervals"], info)
    print("verified", info["counts"])
    print("maximum absolute differences", dict(ERRORS))


if __name__ == "__main__":
    main()

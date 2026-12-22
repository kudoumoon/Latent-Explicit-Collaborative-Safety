"""Post hoc descriptions in the E4.56 report. These never modify the decision or raw tables."""
from collections import defaultdict
import csv
import sys

import numpy as np

from recount import DATA, LAYOUTS, PANELS, close, digest, load, require


def tables():
    for line in (DATA/"SHA256SUMS").read_text().splitlines():
        sig, name = line.split()
        require(digest(DATA/name) == sig, name)
    pairs, slots, switches = defaultdict(dict), defaultdict(list), defaultdict(dict)
    for r in load("pairs"):
        if (r["post"], r["move"]) != ("far", "on") or r["bg"] not in ("X", "r"):
            continue
        key = r["panel"], r["layout"], r["segment"]
        edge = r["query"], r["bg"]
        require(r["at_risk"] and edge not in pairs[key], (key, edge))
        require(r["y0"] == 0 and r["y1"] == int(r["segment"] == 2), "wrong geometry")
        pairs[key][edge] = r
    for r in load("links"):
        slots[r["panel"], r["layout"], r["segment"]].append(r)
    for r in load("switches"):
        if r["kind"] == "distance":
            k = r["panel"], r["layout"]
            edge = r["query"], r["bg"]
            require(r["at_risk"] and edge not in switches[k], "distance support")
            switches[k][edge] = r
    require(len(pairs) == len(slots) == 144 and len(switches) == 48, "keys")
    return pairs, slots, switches


def measures(rows, links):
    require(len(rows) == 4 and len(links) == 64, "coverage")
    def avg(name):
        return sum(r[name] for r in rows.values())/4

    out = {
        "cross": avg("cross"),
        "cross_minus_same": avg("cross")-avg("same"),
        "joint_product": 2*avg("order"),
        "old_anchor_singles": avg("weight_first")+avg("value_first"),
        "weight_first_minus_value_last": avg("weight_first")-avg("value_last"),
        "weight_last_minus_value_first": avg("weight_last")-avg("value_first"),
    }
    close(out["old_anchor_singles"]+out["joint_product"], out["cross"], "old anchor")
    for name in ("round_ref", "gap_ref"):
        out[name] = avg(name)
    for r in links:
        i, j = r["sender"], r["receiver"]
        x = sum(r[f+"_"+s] for f in ("preference", "value") for s in "bc")
        group = "later_to_earlier" if i > j else "earlier_to_later" if i < j else "same"
        keys = [group, "slot_%d_to_%d" % (i, j)]
        if i != j:
            keys.append("cross_"+r["branch"])
        for k in keys:
            out[k] = out.get(k, 0.)+x
    close(out["earlier_to_later"]+out["later_to_earlier"], out["cross"], "slot order")
    close(out["same"], avg("same"), "diagonal")
    return out


def per_layout(panel, layout, pairs, slots, switches):
    points = []
    for t in (0, 1, 2):
        k = panel, layout, t
        points.append(measures(pairs[k], slots[k]))
    middle, last = points[1:]
    diff = {f: last[f]+(1 if f.endswith("_ref") else -1)*middle[f] for f in last}
    swap = switches[panel, layout]
    require(set(swap) == set(pairs[panel, layout, 1]), "distance pairing")
    for name, sign in (("window_first", -1), ("head_first", 1)):
        diff[name+"_window_minus_head"] = sum(
            r["cross_window"]-r["cross_head"]+sign*2*r["cross_order"] for r in swap.values()
        )/4
    for row in points+[diff]:
        for name in ("round_ref", "gap_ref"):
            row["cross_minus_"+name] = row["cross"]-row[name]
    return points+[diff]


def emit(data, name, indexes, writer):
    for t, step in enumerate(("first", "middle", "last", "last-middle")):
        block = [r[t] for r in data]
        for field in sorted(block[0]):
            x = np.array([r[field] for r in block])
            lo, hi = np.percentile(x[indexes].mean(1), [2.5, 97.5])
            writer.writerow([name, step, field, len(x), int((x > 0).sum())]+
                            [f"{v:.10f}" for v in (x.mean(), lo, hi)])


def cases(pairs, writer):
    writer.writerow(["panel", "layout", "query", "before", "after", "middle_before_risk",
                     "middle_after_risk_b", "middle_after_risk", "middle_after_hazard",
                     "last_before_risk", "last_after_risk", "cross_middle", "cross_last",
                     "cross_last_minus_middle", "early_b", "early", "early_from_prefix",
                     "last_warning", "last_flip", "positive_slope"])
    for p in PANELS:
        for l in LAYOUTS:
            for edge, m in sorted(pairs[p, l, 1].items()):
                z = pairs[p, l, 2][edge]
                require((z["uid_before"], z["uid_after"]) ==
                        (m["uid_before"], m["uid_after"]), "fixed history")
                slope = z["cross"]-m["cross"]
                alert = m["after_risk"] >= .5
                writer.writerow([p, l, m["query"], m["before"], m["after"], m["before_risk"],
                                 m["after_risk_b"], m["after_risk"], m["after_hazard"],
                                 z["before_risk"], z["after_risk"], m["cross"], z["cross"], slope,
                                 int(m["after_risk_b"] >= .5), int(alert),
                                 int(alert and m["after_hazard"] < .5), int(z["after_risk"] >= .5),
                                 int(z["delta_alert"]), int(slope > 0)])


def main():
    require(len(sys.argv) == 2 and sys.argv[1] in ("cases", "details"), "use cases or details")
    data = tables()
    writer = csv.writer(sys.stdout, lineterminator="\n")
    if sys.argv[1] == "cases":
        cases(data[0], writer)
        return
    writer.writerow(["panel", "segment", "metric", "layouts", "positive", "estimate", "lo", "hi"])
    indexes = np.random.default_rng(456).integers(0, 24, (10000, 24))
    for panel in PANELS:
        emit([per_layout(panel, l, *data) for l in LAYOUTS], panel, indexes, writer)


if __name__ == "__main__":
    main()

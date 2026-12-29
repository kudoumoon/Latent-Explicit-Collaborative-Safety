"""Use the same resampled layouts for all terms, templates and paired differences."""
from collections import defaultdict
import numpy as np

from experiments.E4_52_history_binding.protocol import check
from .rollup import CONTROLS, STEPS
from .queries import groups, FIELDS

P = ("warp", "uniform")
LAYOUT_IDS = tuple(range(455101, 455125))
BOUNDS = ("round_ref", "gap_ref", "exchange_gap_ref", "exchange_round_ref")
SWAPS = tuple(k+s for k in FIELDS for s in ("", "_window", "_head", "_order"))+BOUNDS
STATS = ("total", "logit_b", "logit_c", "cross", "cross_b", "cross_c", "same", "same_b", "same_c",
         "pool_cross", "pool_same", "cond", "taps", "bias", "gap", "gap_ref", "round_ref",
         "start", "reg", "cam", "mlp", "round", "preference", "value", "order",
         "weight_minus_value", "weight_first", "weight_last", "value_first", "value_last",
         "abs_order", "common_weight", "common_value", "common_order",
         "preference_b", "preference_c", "value_b", "value_c",
         "same_preference", "same_value", "same_order", "same_weight_minus_value",
         "same_common_weight", "same_common_value", "same_common_order",
         "delta_hazard", "delta_risk", "delta_prefix", "delta_current", "delta_alert")
INTR = tuple(k+s for k in ("total", "logit_b", "logit_c", "cross", "cross_b", "cross_c", "same",
                           "start", "reg", "cam", "mlp", "round", "taps", "pool_cross", "pool_same",
                           "cond", "gap", "abs_total", "abs_cross")
             for s in ("", "_update", "_head"))+("gap_ref", "exchange_gap_ref", "risk_change")


def census(table):
    """All eligible contrasts. An incomplete paired control is kept by background only."""
    cases = defaultdict(list)
    for row in table:
        if row["at_risk"]:
            key = (row["post"], row["move"], row["bg"], row["segment"])
            cases[key].append(row)
    for (post, move), backgrounds in CONTROLS.items():
        label = post+"_"+move
        for t, key in enumerate(STEPS):
            for bg in ("X", "r", "q"):
                sample = cases[post, move, bg, t]
                check(len(sample) in (0, 96), "partial control")
                if sample:
                    yield label+"_"+bg, key, sample, 2
            combined = [cases[post, move, bg, t] for bg in backgrounds]
            if all(combined):
                yield label, key, combined[0]+combined[1], 4


def within_image(table):
    """Same two histories. Change only which candidate reads them. Exploratory."""
    pairs = defaultdict(dict)
    for r in table:
        if r["at_risk"]:
            key = tuple(r[k] for k in ("panel", "layout", "before", "after", "segment"))
            check(r["move"] not in pairs[key], "duplicated query for history edge")
            pairs[key][r["move"]] = r
    out = defaultdict(list)
    for pair in pairs.values():
        if set(pair) != {"off", "on"}:
            continue
        a, b = pair["on"], pair["off"]
        check(a["query"] != b["query"] and a["post"] == b["post"], "query match")
        key = a["post"]+"_query_"+a["bg"], STEPS[a["segment"]]
        z = {k: a[k]+b[k] if k in BOUNDS else a[k]-b[k] for k in STATS}
        out[key].append(dict(panel=a["panel"], layout=a["layout"], **z))
    return out


def layout_grid(group, columns, per_cell):
    grid = defaultdict(list)
    for row in group:
        grid[row["panel"], row["layout"]].append([row[k] for k in columns])
    check(set(grid) == {(p, l) for p in P for l in LAYOUT_IDS}
          and all(len(x) == per_cell for x in grid.values()), "layout pairing")
    x = np.array([[grid[p, l] for l in LAYOUT_IDS] for p in P], dtype=np.float64)
    check(np.isfinite(x).all(), "non-finite layout cell")
    return x.mean(2)


def difference(a, b, columns):
    z = a-b
    for i, key in enumerate(columns):
        if key in BOUNDS:
            z[..., i] = a[..., i]+b[..., i]
    return z


def compare(table, interactions, switches):
    cells = {}
    for label, step, group, size in census(table):
        cells[label, step] = (layout_grid(group, STATS, size), STATS, size)
    for (label, step), group in within_image(table).items():
        cells[label, step] = (layout_grid(group, STATS, 2), STATS, 2)
    for k, step in enumerate(STEPS):
        group = [r for r in interactions if r["segment"] == k]
        cells["interaction", step] = (layout_grid(group, INTR, 2), INTR, 2)
    for label, step, group, size in groups(switches):
        cells[label, step] = (layout_grid(group, SWAPS, size), SWAPS, size)
    for (label, step), (v, columns, size) in list(cells.items()):
        if step != "last" or (label, "middle") not in cells:
            continue
        ref, names, count = cells[label, "middle"]
        check(names == columns and count == size, "unpaired segment comparison")
        cells[label, "last-middle"] = (difference(v, ref, columns), columns, size)
    return cells


def bootstrap(table, interactions, switches):
    indices = np.random.default_rng(456).integers(0, 24, size=(10000, 24))
    draw = np.zeros((10000, 24), dtype=np.float64)
    np.add.at(draw, (np.arange(10000)[:, None], indices), 1.)
    draw /= 24.
    records = []
    for (label, step), (v, columns, size) in compare(table, interactions, switches).items():
        for key, values in zip((*P, "warp-uniform"), (*v, difference(v[0], v[1], columns)), strict=True):
            lo, hi = np.quantile(draw @ values, (.025, .975), axis=0)
            means = values.mean(0)
            for j, name in enumerate(columns):
                records.append(dict(panel=key, contrast=label, segment=step, metric=name,
                                    cells_per_layout=size, n=24, estimate=means[j], lo=lo[j], hi=hi[j],
                                    positive=int((values[:, j] > 0).sum()),
                                    negative=int((values[:, j] < 0).sum())))
    return records


def verdict(intervals):
    data = {(x["panel"], x["contrast"], x["segment"], x["metric"]): x for x in intervals}
    check(len(data) == len(intervals), "repeated interval")
    result = {}
    for p in P:
        primary = {}
        for step in ("last", "last-middle"):
            val = data[p, "far_on", step, "cross"]
            ref = data[p, "far_on", step, "gap_ref"]["estimate"]
            primary[step] = dict(mean=val["estimate"], lo=val["lo"], hi=val["hi"],
                                 positive=val["positive"], reference=ref,
                                 ci_positive=bool(val["lo"] > 0),
                                 exceeds_reference=bool(val["estimate"] > ref))
        direction = all(x["ci_positive"] for x in primary.values())
        resolved = all(x["exceeds_reference"] for x in primary.values())
        result[p] = dict(results=primary, role="primary" if p == "warp" else "paired_recheck",
                         direction=direction, exceeds_reference=resolved,
                         meets_both=direction and resolved)
    return result

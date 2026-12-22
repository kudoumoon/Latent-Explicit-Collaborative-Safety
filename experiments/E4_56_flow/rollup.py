"""Aggregate paired score changes. All scored units are segment logits unless marked."""
from collections import defaultdict
import numpy as np

from experiments.E4_52_history_binding.protocol import check

LAYERS = 34
CORE = 1+4*LAYERS
N_BRANCH = 4
SELF = np.eye(4, dtype=bool)
CROSS = ~SELF
TERMS = ("preference", "value", "order", "common_weight", "common_value", "common_order")
MAIN = ("far", "on")
CONTROLS = {MAIN: ("X", "r"), ("near", "on"): ("X", "r"),
            ("far", "off"): ("X", "q"), ("near", "off"): ("X", "q")}
STEPS = ("first", "middle", "last")


def children(z):
    """[row, branch, child term, receiver, readout] in the frozen observer's order."""
    check(z.shape[1:] == (181, 4, 2), "branch dimensions")
    return z[:, CORE:].reshape(-1, N_BRANCH, 11, 4, 2)


def layer_terms(z):
    return z[:, 1:CORE].reshape(-1, LAYERS, 4, 4, 2)


def split(z):
    """Absolute error references are taken before any averaging over pairs or components."""
    f = layer_terms(z)
    part = children(z)
    piece = part[:, :, :8].reshape(-1, N_BRANCH, 2, 4, 4, 2)
    diag = piece[:, :, :, SELF, :].sum((1, 3))
    cross = piece[:, :, :, CROSS, :].sum((1, 3))
    cols = dict(start=z[:, 0].sum((1, 2)), total=z[:, :CORE].sum((1, 2, 3)),
                round_ref=abs(f[:, :, 3]).sum((1, 2, 3)),
                gap_ref=abs(part[:, :, 10]).sum((1, 2, 3)))
    for i, name in enumerate(("reg", "cam", "mlp", "round")):
        cols[name] = f[:, :, i].sum((1, 2, 3))
    for i, name in enumerate(("cond", "bias", "gap"), 8):
        cols[name] = part[:, :, i].sum((1, 2, 3))
    for key, val in (("logit", z[:, :CORE].sum((1, 2))), ("cross", cross[:, 0]),
                     ("same", diag[:, 0]), ("pool_cross", cross[:, 1]),
                     ("pool_same", diag[:, 1])):
        cols[key+"_b"], cols[key+"_c"] = val.T
        if key != "logit":
            cols[key] = val.sum(1)
    cols["taps"] = f[:, [27, 33], :2].sum((1, 2, 3, 4))
    close = cols["taps"]-sum(cols[k] for k in
                             ("cross", "same", "pool_cross", "pool_same", "cond", "bias", "gap"))
    check(abs(close).max() < 1e-7, "parent/child attribution")
    return cols


def source_check(z, v):
    """v is [row,branch,head,receiver,sender,term,readout]."""
    check(v.shape == (len(z), 4, 16, 4, 4, 7, 2) and np.isfinite(v).all(), "message dimensions")
    by_head = v.sum(2)
    parts = children(z)
    error = []
    for i, j in ((0, 0), (4, 3)):
        tag_pair = by_head[..., j:j+2, :].sum(-2).swapaxes(2, 3)
        error.append(float(abs(tag_pair-parts[:, :, i:i+4]).max()))
    error.append(float(abs(by_head[..., 6, :].sum(3)-parts[:, :, 8]).max()))
    check(not v[:, :, :, :, 1:, 6].any(), "condition indexed as image")
    check(max(error) < 1e-7, "offline key/value contributions do not reconstruct captured scores")
    return np.array(error)


def add_sources(v):
    """All branches and heads. Keep the sign and report sensitivity to allocation order."""
    terms = v.sum((1, 2))
    out = {}
    for tag, loc in (("", CROSS), ("same_", SELF)):
        values = terms[:, loc].sum(1)
        for i, k in enumerate(TERMS):
            out[tag+k] = values[:, i].sum(-1)
            if i < 3:
                out[tag+k+"_b"], out[tag+k+"_c"] = values[:, i].T
        w, d, u = (out[tag+k] for k in TERMS[:3])
        out[tag+"weight_minus_value"] = w-d
        out[tag+"weight_first"] = w-u
        out[tag+"weight_last"] = w+u
        out[tag+"value_first"] = d-u
        out[tag+"value_last"] = d+u
        out[tag+"abs_order"] = abs(u)
    return out


def alternatives(x, y, xx, yy):
    """x=G0 dU0, y=G1 dU1, xx=G1 dU0, yy=G0 dU1."""
    total = y-x
    inside = .5*((y+yy)-(x+xx))
    head = .5*((y-yy)+(xx-x))
    check(np.max(abs(inside+head-total)) < 1e-7, "interaction algebra")
    return total, inside, head


def interaction_pairs(table, vals, exchanged, cumulative):
    """Contrast matched r minus X backgrounds. No averaging across q-conditioned paths."""
    fields = ("total", "logit_b", "logit_c", "start", "reg", "cam", "mlp", "round",
              "taps", "cross", "cross_b", "cross_c", "same", "pool_cross", "pool_same",
              "cond", "gap", "bias")
    groups = defaultdict(dict)
    for k, r in enumerate(table):
        if (r["post"], r["move"]) == MAIN and r["bg"] in CONTROLS[MAIN]:
            check(r["at_risk"], "prior collision in primary contrast")
            u = (r["panel"], r["layout"], r["query"], r["segment"])
            check(r["bg"] not in groups[u], "duplicate background")
            groups[u][r["bg"]] = k
    result = []
    for (panel, layout, q, segment), g in groups.items():
        a, b = g["X"], g["r"]
        record = dict(panel=panel, layout=layout, query=q, segment=segment,
                      start_a=table[a]["before"], end_a=table[a]["after"],
                      start_b=table[b]["before"], end_b=table[b]["after"])
        for name in fields:
            x, xg = vals[name], exchanged[name]
            total, inside, head = alternatives(x[a], x[b], xg[a], xg[b])
            record.update({name: total, name+"_update": inside, name+"_head": head})
        for k in ("total", "cross"):
            for t in ("", "_update", "_head"):
                record["abs_"+k+t] = abs(record[k+t])
        record["gap_ref"] = vals["gap_ref"][a]+vals["gap_ref"][b]
        record["exchange_gap_ref"] = (record["gap_ref"] + exchanged["gap_ref"][a]+
                                       exchanged["gap_ref"][b])*.5
        record["risk_change"] = cumulative[b]-cumulative[a]
        result.append(record)
    check(len(result) == len(table)//12, "background interaction coverage")
    return result


def cumulative_parts(h0, h1, s0, s1, c0, c1):
    """Exact change in cumulative risk from the previous prefix and current hazard."""
    prefix = (s1-s0)*(1-(h0+h1)*.5)
    current = (h1-h0)*(1-(s0+s1)*.5)
    check(np.max(abs(prefix+current-(c1-c0))) < 1e-10, "prefix probability mismatch")
    return prefix, current

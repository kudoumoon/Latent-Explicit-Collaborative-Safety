"""Exploratory re-expression of the same endpoints under a distance or path change."""
import numpy as np

from experiments.E4_52_history_binding.protocol import check
from .rollup import MAIN, CONTROLS, STEPS, alternatives, split

KINDS = ("distance", "path")
FIELDS = ("total", "logit_b", "logit_c", "cross", "cross_b", "cross_c", "same", "pool_cross",
          "pool_same", "cond", "gap", "reg", "cam", "mlp", "start", "round", "taps")


def pair_indices(table):
    """Involutions in a row list. No matching on score, label or file order."""
    index = {(r["left"], r["right"]): i for i, r in enumerate(table)}
    check(len(index) == len(table), "duplicated ordered endpoints")
    result = []
    for i, r in enumerate(table):
        a, b = r["left"], r["right"]
        s = a % 6
        check(s == b % 6 and s % 3 == r["segment"] and "UV"[s//3] == r["query"],
              "slot mismatch")
        hold = (0, 2, 1)[s % 3]+3*(s//3)
        switch = (s+3) % 6
        j, k = (index[a-s+h, b-s+h] for h in (hold, switch))
        for ix in (j, k):
            u = table[ix]
            check(all(r[d] == u[d] for d in ("before", "after", "layout", "panel", "post")),
                  "changed history")
        check(r["query"] == table[j]["query"] and r["bg"] == table[j]["bg"]
              and r["move"] == table[j]["move"] and r["query"] != table[k]["query"]
              and r["segment"] == table[k]["segment"] and r["move"] != table[k]["move"]
              and {"X": "X", "r": "q", "q": "r"}[r["bg"]] == table[k]["bg"], "query alignment")
        result.append([j, k])
    out = np.asarray(result)
    for col in out.T:
        check(np.array_equal(col[col], np.arange(len(table))), "non-involutive match")
    return out


def cross_dots(edges, bank, ids, gradients, view):
    """Fix the observation window for each edge. Apply its paired query's two derivatives."""
    n = len(edges)
    check(ids.shape == (n, 2) and n == 12, "query pairs")
    a, b = (np.array([r[k] for r in edges]) for k in ("i", "j"))
    out = np.zeros((n, 2, bank.shape[1], 4, 2))
    resolution = 0.
    for t in range(4):
        for h, x in view(bank, t):
            key = ("base", "offset")[h]
            w = slice(6144*t, 6144*(t+1)) if not h else slice(9*(t-1), 9*t)
            g, err = (gradients[key+suffix][ids.ravel(), w] for suffix in ("", "_error"))
            f = x @ np.ascontiguousarray(np.concatenate((g, err), axis=0).T)
            diff = (f[b]-f[a]).transpose(0, 2, 1)
            out[:, :, :, t, h] = diff[np.arange(n)[:, None], np.arange(2*n).reshape(n, 2)]
            resolution = max(resolution, float(abs(diff[:, 2*n:]).max()))
    check(resolution < 1e-7, "cross-query quadrature")
    return out, resolution


def verify_exchange(table, positions, pairs, features, gradients, values, core):
    """Independent endpoint dot products under both cross-query functionals."""
    left, right = (np.array([table[i][k] for i in positions]) for k in ("left", "right"))
    ids = pairs[positions]
    rows = np.asarray(positions)
    high = 0.
    for start in range(0, len(rows), 72):
        sl = slice(start, start+72)
        dx = features[right[sl]]-features[left[sl]]
        for j, (tag, cut) in enumerate((("base", slice(0, 24576)), ("offset", slice(24576, None)))):
            truth = np.einsum("bd,bkd->bk", dx[:, cut], gradients[tag][ids[sl]])
            parts = values[sl, :, :core, :, j].sum((2, 3))
            high = max(high, float(abs(parts-truth).max()))
    check(high < 1e-7, "cross-query endpoint check")
    return high


def separate_queries(table, score, crossed):
    paired = pair_indices(table)
    a = split(score)
    out = []
    for col, kind in enumerate(KINDS):
        y = split(crossed[:, col])
        for i, r in enumerate(table):
            if (r["post"], r["move"]) != MAIN or r["bg"] not in CONTROLS[MAIN]:
                continue
            if kind == "distance" and r["segment"] != 2:
                continue
            j = paired[i, col]
            other = table[j]
            live = int(r["at_risk"] and other["at_risk"])
            record = dict(panel=r["panel"], layout=r["layout"], query=r["query"], bg=r["bg"],
                          before=r["before"], after=r["after"], kind=kind, segment=r["segment"],
                          paired_query=other["query"], paired_segment=other["segment"], at_risk=live)
            for name in FIELDS:
                v, u = a[name], y[name]
                total, window, head = alternatives(v[j], v[i], u[j], u[i])
                record.update({name: total, name+"_window": window, name+"_head": head,
                               name+"_order": .5*(v[i]+v[j]-u[j]-u[i])})
            for name in ("gap_ref", "round_ref"):
                record[name] = a[name][i]+a[name][j]
                record["exchange_"+name] = (record[name]+y[name][i]+y[name][j])*.5
            out.append(record)
    check(len(out) == len(table)//36*8, "query comparison count")
    return out


def groups(table):
    """Only a matched at-risk population can be compared across segments."""
    for bg in ("X", "r", "both"):
        counts = 4 if bg == "both" else 2
        rows = [r for r in table if (bg == "both" or r["bg"] == bg) and r["at_risk"]]
        dist = [r for r in rows if r["kind"] == "distance"]
        yield "window_"+bg, "last-middle", dist, counts
        if bg == "both":
            continue
        for i, name in enumerate(STEPS):
            sample = [r for r in rows if r["kind"] == "path" and r["segment"] == i]
            if bg == "r" and i == 2:
                check(not sample, "prior collision")
                continue
            yield "path_"+bg, name, sample, counts

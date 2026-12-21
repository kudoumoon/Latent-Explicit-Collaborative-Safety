"""Nine-cell tests. A layout, never a path or frame, is the resampling unit."""
import csv

import numpy as np

from experiments.E4_52_history_binding.protocol import check
from .kernel import hazards
from .scene import STATES, EPS, gap

PRIMARY = ("near", "far")
CONTROL = ("swap", "other", "action", "current")
COMPARATORS = CONTROL + ("rgb", "rgb_exact", "vae", "global_b33", "scene", "prediction")


def table(path, values):
    check(bool(values), "empty table")
    with path.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(values[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(values)


def physical(xy, directions):
    labels = [[gap(pos, action[:2], action[3]) < -EPS for action in path]
              for pos, paths in zip(xy, directions, strict=True) for path in paths]
    blocked = np.array(labels, float)
    check((np.diff(blocked, axis=1) >= 0).all(), "non-nested geometry")
    return blocked


def streams(name, score):
    if name in ("scene", "prediction"):
        risk = score if name == "scene" else 1. - score
        delta = np.diff(risk, axis=1, prepend=0.)
        call = risk >= .5 if name == "scene" else score < .8
        # Prediction can decrease, and has no defined first-event mass.
        return delta, risk, None, call
    risk, event = hazards(score)
    return score, risk, event, risk >= .5


def contrasts(v):
    """v[state, path, segment] in the published U,V,X order for both posts."""
    check(v.shape == (9, 2, 3), "incomplete layout")
    for path, own in enumerate("UV"):
        for j, segment in enumerate(PRIMARY):
            for fixed in "UVX":
                if j == 1 and fixed == own:
                    continue
                names = [cur+fixed if not j else fixed+cur for cur in (own, "VU"[path], "X")]
                a, b, x = [v[STATES.index(state), path, j+1] for state in names]
                yield dict(path=own, segment=segment, fixed=fixed, own=a, adjacent=b, outside=x,
                           hit=int(a > max(b, x)), tie=int(a == max(b, x)),
                           margin=a-max(b, x), target=a-x, target_abs=abs(a-x), nuisance=abs(b-x),
                           selectivity=a-x-abs(b-x))


def flip(v):
    """Both within-pair and across-history orderings are required."""
    duos = []
    for path in range(2):
        i, j = [STATES.index(s) for s in (("UV", "VU") if not path else ("VU", "UV"))]
        near, later = v[i, path, 1:3]
        early, far = v[j, path, 1:3]
        duos.append(int(near > later and far > early and near > early and far > later))
    return duos


def layout_record(v, mass):
    checks = list(contrasts(v))
    check(len(checks) == 10, "incomplete nine-cell tests")
    pair = flip(v)
    out = dict(hit=np.mean([c["hit"] for c in checks]), flip=np.mean(pair), both=min(pair))
    if mass is not None:
        pairs = flip(mass[..., :3])
        out.update(event_flip=np.mean(pairs), event_both=min(pairs))
    for name in PRIMARY:
        section = [row for row in checks if row["segment"] == name]
        for column in ("hit", "target", "target_abs", "nuisance", "selectivity", "margin", "tie"):
            out[name+"_"+column] = np.mean([r[column] for r in section])
    # Same history, one eligible positive path. Far only if both paths reached that segment.
    for j, name in enumerate(PRIMARY):
        orders = []
        for i, state in enumerate(STATES):
            if state[j] == "X" or (j == 1 and state[0] != "X"):
                continue
            p = "UV".index(state[j])
            orders.append(v[i, p, j+1] > v[i, 1-p, j+1])
        check(len(orders) == (6 if j == 0 else 2), "paired path count")
        out[name+"_pair_hit"] = np.mean(orders)
    # Changing the far off-path post cannot change which near segment is traversed.
    i, j = STATES.index("UV"), STATES.index("UX")
    k, m = STATES.index("VU"), STATES.index("VX")
    out["near_with_rival_far"] = .5*(abs(v[i, 0, 1]-v[j, 0, 1]) + abs(v[k, 1, 1]-v[m, 1, 1]))
    return out, checks


def intervals(records, ids):
    draw = np.random.default_rng(453).integers(0, len(ids), (10000, len(ids)))
    result = []
    vectors = {}
    for method, scores in records.items():
        check(set(scores) == set(ids) and len(ids) == 24, "bootstrap census")
        vectors[method] = {}
        for key in scores[ids[0]]:
            v = np.array([scores[i][key] for i in ids])
            vectors[method][key] = v

    def add(name, key, v):
        lo, hi = np.quantile(v[draw].mean(1), [.025, .975])
        result.append(dict(comparison=name, metric=key, estimate=v.mean(), lo=lo, hi=hi))

    for name, columns in vectors.items():
        for key, v in columns.items():
            add(name, key, v)
    for name in COMPARATORS:
        for key in ("hit", "near_hit", "far_hit"):
            add("b33-minus-"+name, key, vectors["b33"][key]-vectors[name][key])
    for key in ("hit", "near_hit", "far_hit"):
        add("b33-minus-1/3", key, vectors["b33"][key]-1/3)
    return result


def error_counts(risk, call, truth, probabilistic):
    check(risk.shape == call.shape == truth.shape and len(risk), "misaligned decisions")
    return dict(n=truth.size, block=int(truth.sum()), free=int((~truth).sum()),
                false_safe=int((truth & ~call).sum()), false_block=int((~truth & call).sum()),
                brier=np.mean((risk-truth)**2) if probabilistic else "",
                mean_risk=risk.mean())

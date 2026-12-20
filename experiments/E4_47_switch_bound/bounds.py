"""E4.47. One layout has two histories and a pair of matched noise draws.

All policies except the two address rules are hindsight bounds on the frozen
development panel. No fitted classifier or extra video generation.
"""
import numpy as np

from experiments.E4_29_increment.run import check
from experiments.E4_38_reread.routes import ARMS, CELL

TOL = 1e-12
GROUPS = {"C": (0, 1), "N": (0,), "H": (1,), "Q": ()}
NATIVE, INDEXED, UNIFORM = (ARMS.index(k) for k in ("native", "indexed", "uniform"))


def equal(x, y, what):
    check(np.all(np.abs(np.asarray(x) - y) <= TOL), what)


def address(cells):
    """Input is only a list of geometry-derived pairs, with no world metadata."""
    return any(token // CELL == 2 for _, tokens in cells for token in tokens)


def switches(delta, support, time_two):
    """Indices are history, noise. The unsupported history always contributes zero."""
    delta = np.asarray(delta, dtype=np.float64)
    mask = np.broadcast_to(np.asarray(support, dtype=bool)[:, None], (2, 2))
    t2 = np.broadcast_to(np.asarray(time_two, dtype=bool)[:, None], (2, 2))
    check(delta.shape == (2, 2) and np.isfinite(delta).all() and
          not t2[~mask].any() and not delta[~mask].any(), "invalid zero-support cell")
    return {name: (delta.sum(axis=axes, keepdims=True) > 0) & mask
            for name, axes in GROUPS.items()} | {"address": t2, "support": mask}


def cross(x):
    return float((x[1, 1] - x[1, 0]) - (x[0, 1] - x[0, 0]))


def projection(delta, gate, support):
    x, g = (np.asarray(a, dtype=np.float64) for a in (delta, gate))
    check(x.shape == g.shape == (2, 2) and np.all((g == 0) | (g == 1)), "2x2 binary")
    for k, available in enumerate(support):
        check(available or (not g[k].any() and not x[k].any()), "unsupported read")
    signs = np.array([-1., 1.])

    def terms(a):
        return np.array([np.mean(a), np.mean(a * signs[:, None]),
                         np.mean(a * signs[None, :]), cross(a) / 4.])

    parts = terms(x) * terms(g)
    realized = np.mean(x * g)
    equal(parts.sum(), realized, "orthogonal decomposition")
    maximum = abs(cross(x)) * int(sum(support)) / 16.
    check(abs(parts[3]) <= maximum + TOL, "interaction bound")
    return dict(mean_gain=float(realized), interaction_bound=maximum, delta_cross=cross(x),
                gate_cross=cross(g), **dict(zip(("constant", "history", "noise", "interaction"),
                                                  parts.tolist(), strict=True)))


def layout(loss, protected, signed, support, time_two):
    """Matrices are [history, paired noise, arm], in the frozen E4.38 order."""
    for a in (loss, protected, signed):
        check(a.shape == (2, 2, len(ARMS)) and np.isfinite(a).all(), "layout inputs")
    check(np.all((loss >= 0) & (loss <= 1) & (protected >= 0) & (protected <= 1)),
          "MSE range")
    gain = loss[..., NATIVE] - loss[..., INDEXED]
    qk = loss[..., UNIFORM] - loss[..., INDEXED]
    gates = switches(gain, support, time_two)
    native_correct = np.sign(signed[..., NATIVE]) * np.array([[-1], [1]])
    records = {}

    def metrics(a, gate=None):
        def take(values):
            if gate is None:
                return values[..., a]
            return np.where(gate, values[..., INDEXED], values[..., NATIVE])

        s = take(signed)
        correct = np.sign(s) * np.array([[-1], [1]])
        err = (1. - correct) / 2.
        result = dict(loss=float(take(loss).mean()), protected=float(take(protected).mean()),
                      off_error=float(err[0].mean()), on_error=float(err[1].mean()),
                      ties=int((correct == 0).sum()),
                      strict_repairs=int(((correct == 1) & (native_correct == -1)).sum()),
                      strict_damage=int(((correct == -1) & (native_correct == 1)).sum()),
                      net_credit=float((correct - native_correct).sum() / 2),
                      rank=float((1 + np.sign(s[1] - s[0])).mean() / 2))
        return result

    fixed = {name: metrics(a) for a, name in enumerate(ARMS)}
    for name, gate in gates.items():
        records[name] = dict(metrics=metrics(None, gate), read=gate.astype(int).tolist(),
                             native_projection=projection(gain, gate, support),
                             uniform_projection=projection(qk, gate, support))
    check(records["support"]["metrics"] == fixed["indexed"], "support alias")
    oracle_loss = np.minimum(loss[..., NATIVE], loss[..., INDEXED])
    h_loss = np.minimum(loss[..., NATIVE].mean(1), loss[..., INDEXED].mean(1))
    extra = (np.abs(gain).sum(1) - np.abs(gain.sum(1))) / 4
    equal(h_loss - oracle_loss.mean(1), extra, "per-history oracle identity")
    equal(records["Q"]["metrics"]["loss"], oracle_loss.mean(), "request oracle")
    equal(records["H"]["metrics"]["loss"], h_loss.mean(), "history oracle")
    equal(records["C"]["metrics"]["loss"], min(fixed[a]["loss"] for a in ARMS[:2]),
          "layout oracle")
    for a, b in (("C", "H"), ("C", "N"), ("H", "Q"), ("N", "Q")):
        check(records[a]["metrics"]["loss"] + TOL >= records[b]["metrics"]["loss"],
              "nested oracle order")
    return dict(fixed=fixed, selectors=records, sign_flips=(gain[:, 0] * gain[:, 1] < 0).tolist(),
                H_minus_Q_by_history=extra.tolist(), support=list(map(bool, support)),
                maximum_strict_repairs=fixed["indexed"]["strict_repairs"],
                address=list(map(bool, time_two)), native_minus_indexed=gain.tolist(),
                uniform_minus_indexed=qk.tolist())


def columns(rows):
    """One scalar per layout. Counts in these tables are per layout."""
    output = {}
    for row in rows:
        for branch in ("fixed", "selectors"):
            for name, obj in row[branch].items():
                stats = obj if branch == "fixed" else obj["metrics"]
                for key, value in stats.items():
                    output.setdefault(f"{name}_{key}", []).append(value)
                if branch == "selectors":
                    output.setdefault(f"{name}_reads", []).append(sum(map(sum, obj["read"])))
                    for ref in ("native", "uniform"):
                        for key, value in obj[ref + "_projection"].items():
                            output.setdefault(f"{name}_{ref}_{key}", []).append(value)
        output.setdefault("sign_flips", []).append(sum(row["sign_flips"]))
        output.setdefault("max_repairs", []).append(row["maximum_strict_repairs"])
    check(all(len(v) == len(rows) for v in output.values()), "ragged layout record")
    return {k: np.array(v, dtype=float) for k, v in output.items()}


def aggregate(data, weights):
    """Reselect the best fixed rules in every replicate; paired layout resampling."""
    check(weights.ndim == 2 and np.all(weights >= 0), "weights")
    equal(weights.sum(1), 1., "normalized layout weights")
    result = {k: weights @ x for k, x in data.items()}

    def fixed(field):
        return np.column_stack([result[f"{k}_{field}"] for k in ARMS])

    losses = fixed("loss")
    eligible = fixed("protected") <= 1.01 * result["native_protected"][:, None]
    for field in ("off_error", "on_error"):
        eligible &= fixed(field) <= result["native_" + field][:, None]
    check(eligible[:, NATIVE].all(), "native comparison missing")
    chosen = {"F": losses.argmin(1), "F2": losses[:, :2].argmin(1),
              "admissible": np.where(eligible, losses, np.inf).argmin(1)}
    for key, selected in chosen.items():
        for field in ("loss", "protected", "off_error", "on_error", "ties", "strict_repairs",
                      "strict_damage", "net_credit", "rank"):
            result[f"{key}_{field}"] = np.take_along_axis(fixed(field),
                                                          selected[:, None], axis=1)[:, 0]
    for a, b in (("F", "F2"), ("F2", "H"), ("H", "Q"), ("F", "Q"), ("C", "N"),
                 ("C", "H"), ("N", "Q"), ("C", "Q"), ("F2", "Q"), ("admissible", "Q"),
                 ("F", "address"), ("address", "Q"), ("native", "address")):
        result[a + "_minus_" + b] = result[a + "_loss"] - result[b + "_loss"]
    for mid in ("N", "H"):
        equal(result["C_minus_" + mid] + result[mid + "_minus_Q"], result["C_minus_Q"],
              "layout switch identity")
    equal(result["F_minus_F2"] + result["F2_minus_H"] + result["H_minus_Q"],
          result["F_minus_Q"], "fixed reference identity")
    check(all(np.isfinite(x).all() for x in result.values()), "non-finite statistic")
    for name in ("F_minus_Q", "H_minus_Q"):
        values = np.full(len(weights), np.nan)
        np.divide(result[name], result["F_loss"], where=result["F_loss"] > 0, out=values)
        result[name + "_over_F"] = values
    return result, chosen


def summarize(rows, seeds, draw_count=10000):
    k = len(seeds)
    check(len(rows) == k and k > 1 and len(set(seeds)) == k, "layout census")
    table = columns(rows)
    draws = np.random.default_rng(447).integers(k, size=(draw_count, k))
    frequencies = (draws[:, :, None] == np.arange(k)).sum(1) / k
    w = np.concatenate((np.full((1, k), 1. / k), np.eye(k), (1 - np.eye(k)) / (k-1),
                        frequencies))
    result, chosen = aggregate(table, w)

    def number(x):
        return float(x) if np.isfinite(x) else None

    summaries = {}
    for key, v in result.items():
        indiv, leave, boot = v[1:k+1], v[k+1:2*k+1], v[2*k+1:]
        undefined = int(np.isnan(boot).sum())
        summaries[key] = dict(mean=number(v[0]), layouts=list(map(number, indiv)),
                              delete_one=list(map(number, leave)), undefined_draws=undefined,
                              min_seeds=[s for x, s in zip(indiv, seeds, strict=True)
                                         if x == min(indiv)] if np.isfinite(indiv).all() else [],
                              max_seeds=[s for x, s in zip(indiv, seeds, strict=True)
                                         if x == max(indiv)] if np.isfinite(indiv).all() else [],
                              ci=None if undefined else np.percentile(boot, [2.5, 97.5]).tolist())
    selections = {name: dict(arm=ARMS[x[0]], layout=[ARMS[q] for q in x[1:k+1]],
                             delete_one=[ARMS[q] for q in x[k+1:2*k+1]],
                             resampled={a: int((x[2*k+1:] == i).sum()) for i, a in enumerate(ARMS)})
                  for name, x in chosen.items()}

    def passes(name):
        stat = summaries[name]
        return (stat["mean"] is not None and stat["mean"] >= .01
                and stat["ci"] is not None and None not in stat["delete_one"])

    repairs = sum(row["maximum_strict_repairs"] for row in rows)
    required = passes("F_minus_Q_over_F") and repairs > 0
    return dict(seeds=seeds, draws=draw_count, paired_seed=447,
                fixed_selection=selections, stats=summaries, strict_repair_ceiling=repairs,
                necessary_gates=dict(strong_fixed=passes("F_minus_Q_over_F"),
                                     any_strict_repair=repairs > 0,
                                     retain_binary_investigation=required,
                                     noise_increment=passes("H_minus_Q_over_F"),
                                     retain_noise_investigation=required and passes("H_minus_Q_over_F")))

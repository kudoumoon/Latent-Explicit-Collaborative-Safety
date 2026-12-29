"""E4.50 predeclared layout statistics and conjunction of D01a decision gates."""
from itertools import product
import numpy as np

from experiments.E4_29_increment.run import bits, check
from experiments.E4_30_decode.score import credit
from experiments.E4_38_reread.score import interval
from experiments.E4_44_codec_null.common import worlds
from scripts.write_jobs import key, key_4
from .metrics import matched
from .protocol import ARMS, OUTPUTS, SEEDS, SIDES, WORLDS, keys

CONDITIONS = ARMS+OUTPUTS
CONTROLS = tuple(arm for arm in CONDITIONS if arm != "directed")
TARGET = "directed"
BASE = "joint"
RT = "roundtrip"
QUALITY = ("protected_mse", "temporal_mse", "centered_mse")
MEASURES = ("local_mse", "mid_mse", "gap", "mse", "future_mse", "energy",
            "first", "last", "error", "accuracy", *QUALITY)


def mean(values):
    xs = np.asarray(list(values), float)
    check(xs.ndim == 1 and xs.size > 0 and np.isfinite(xs).all(), "nonempty finite average")
    return float(np.mean(xs))


def index_rows(rows):
    expected = {(*k, arm) for k in keys() for arm in CONDITIONS}
    expected |= {(*k[:3], None, RT) for k in keys() if k[-1] == 0}
    indexed = {key(r): r for r in rows}
    check(len(rows) == len(indexed) == 720 and set(indexed) == expected, "score census")
    for (s, w, side, n, arm), r in indexed.items():
        check(r["bit"] == bits(w, side) and r["local_mse"] == r["mse_on" if r["bit"] else "mse_off"]
              and r["p"] == r["mse_off"]-r["mse_on"] and
              r["accuracy"] == credit(r["p"]*(2*r["bit"]-1)) == 1-r["error"] and
              all(np.isfinite(r[k]) and r[k] >= 0 for k in MEASURES), "score arithmetic")
        if arm != RT:
            ref = indexed[s, w, side, n, BASE]
            check(r["first"] == ref["first"] and r["gap"] == ref["gap"], "initial frame")
    return indexed


def matches(indexed):
    pairs = []
    for s, arm in product(SEEDS, (*CONDITIONS, RT)):
        side = "left" if s % 2 else "right"
        other = SIDES[1-SIDES.index(side)]
        for n, fixed, change in product(([None] if arm == RT else [0, 1]),
                                         (0, 1), ("same", "opposite")):
            off, on = worlds(side if change == "same" else other, fixed)
            pair = matched(indexed[s, off, side, n, arm], indexed[s, on, side, n, arm], change)
            pairs.append(dict(seed=s, side=side, n=n, fixed=fixed, arm=arm, **pair))
    check(len(pairs) == 720, "pair census")
    return pairs


def changes(indexed, arm, comparator):
    counts = {a: {b: 0 for b in ("wrong", "tie", "right")} for a in ("wrong", "tie", "right")}
    labels = {0: "wrong", .5: "tie", 1: "right"}
    before, after, delta = [0., 0.], [0., 0.], []
    for k in keys():
        a, b = indexed[(*k, comparator)], indexed[(*k, arm)]
        counts[labels[a["accuracy"]]][labels[b["accuracy"]]] += 1
        before[a["bit"]] += a["error"]
        after[b["bit"]] += b["error"]
        delta.append(a["local_mse"]-b["local_mse"])
    i = int(np.argmin(delta))
    return dict(before=before, after=after, direction_counts=counts,
                strict_repaired=counts["wrong"]["right"], strict_damaged=counts["right"]["wrong"],
                net_credit=sum(before)-sum(after), requests=len(delta),
                worst_request=list(keys()[i]), worst_delta=delta[i])


def layouts(indexed, pairs, noise):
    nmap = {(r["seed"], r["world"], r["side"], r["arm"]): r for r in noise}
    expected = {(*k[:3], arm) for k in keys() for arm in CONDITIONS}
    check(len(nmap) == len(noise) and set(nmap) == expected, "noise census")
    output = []
    for s, arm in product(SEEDS, (*CONDITIONS, RT)):
        sub = [r for k, r in indexed.items() if k[0] == s and k[-1] == arm]
        check(len(sub) == (4 if arm == RT else 8), "layout size")
        row = {name: mean(r[name] for r in sub) for name in MEASURES}
        for change in ("same", "opposite"):
            group = [p for p in pairs if p["seed"] == s and p["arm"] == arm and p["change"] == change]
            check(len(group)*2 == len(sub), "matched pair count")
            row["r_"+change] = mean(p["r"] for p in group)
            row["rank_"+change] = mean(p["rank"] for p in group)
        for k in (0, 1):
            row["error_"+str(k)] = mean(r["error"] for r in sub if r["bit"] == k)
        if arm != RT:
            effects = [n for (u, _, _, v), n in nmap.items() if u == s and v == arm]
            check(len(effects) == 4, "noise pairs")
            row["noise_rgb"] = mean(r["rgb_mse"] for r in effects)
            row["noise_future_rgb"] = mean(r["future_rgb_mse"] for r in effects)
            if arm in ARMS:
                row["noise_z"] = mean(r["z_mse"] for r in effects)
                if arm == "history":
                    check(row["noise_z"] == 0, "identical-input control")
        output.append(dict(seed=s, arm=arm, **row))
    return output


def contrast(x, y, draws):
    """Signed benefit, x minus y. Keep every deletion including 41510."""
    diff = np.asarray(x)-np.asarray(y)
    overall = interval(diff, draws)
    deletions = {str(s): float(np.delete(diff, i).mean()) for i, s in enumerate(SEEDS)}
    positive = overall[0] > 0 and overall[1] > 0 and min(deletions.values()) > 0
    return dict(estimate=overall, leave_one_out=deletions,
                worst_layout=SEEDS[int(np.argmin(diff))], worst_value=float(np.min(diff)),
                positive=bool(positive))


def summarize(rows, noise):
    indexed = index_rows(rows)
    pairs = matches(indexed)
    layout_rows = layouts(indexed, pairs, noise)
    draws = np.random.default_rng(450).integers(0, len(SEEDS), (10000, len(SEEDS)))
    measures, by_arm = {}, {}
    for arm in (*CONDITIONS, RT):
        items = [r for r in layout_rows if r["arm"] == arm]
        check([r["seed"] for r in items] == list(SEEDS), "layout order")
        values = {k: [r[k] for r in items] for k in items[0] if k not in ("arm", "seed")}
        measures[arm] = {k: interval(v, draws) for k, v in values.items()}
        by_arm[arm] = values
    gates = {"calibration_accuracy": measures[RT]["accuracy"][0] >= .90,
             "calibration_rank": measures[RT]["rank_same"][0] >= .90}
    comparisons = {}
    for arm in CONTROLS:
        control, proposal = by_arm[arm], by_arm[TARGET]
        local = contrast(control["local_mse"], proposal["local_mse"], draws)
        baseline = measures[arm]["local_mse"][0]
        relative = local["estimate"][0]/baseline if baseline > 0 else None
        checks = dict(local=local, relative=relative, transitions=changes(indexed, TARGET, arm),
                      detail=contrast(control["centered_mse"], proposal["centered_mse"], draws),
                      midpoint=contrast(control["mid_mse"], proposal["mid_mse"], draws),
                      history=contrast(proposal["r_same"], control["r_same"], draws),
                      opposite=contrast(proposal["r_opposite"], control["r_opposite"], draws))
        check(abs(local["estimate"][0]-checks["midpoint"]["estimate"][0]-
                  checks["history"]["estimate"][0]/4) <= 1.e-12, "paired gain decomposition")
        gates["loss_"+arm] = bool(relative is not None and relative >= .01 and local["positive"])
        if arm in (BASE, "separate"):
            gates["r_"+arm] = checks["history"]["positive"]
        comparisons[arm] = checks
    transitions = comparisons[BASE]["transitions"]
    gates["more_strict_repairs"] = transitions["strict_repaired"] > transitions["strict_damaged"]
    for k in (0, 1):
        gates["error_"+str(k)] = transitions["after"][k] <= transitions["before"][k]
    quality = {}
    for name in QUALITY:
        ref, value = measures[BASE][name][0], measures[TARGET][name][0]
        paired = contrast(by_arm[BASE][name], by_arm[TARGET][name], draws)
        gates[name] = bool(ref > 0 and value <= 1.01*ref)
        quality[name] = dict(ratio=value/ref if ref > 0 else None, delta=paired)
    history_count = sum(p["change"] == "same" and p["arm"] == RT for p in pairs)
    check(history_count == 24, "calibration pair count")
    summary = dict(arms=measures, comparisons=comparisons, safeguards=quality,
                   versus_joint={a: changes(indexed, a, BASE) for a in CONDITIONS},
                   calibration_pairs=history_count, gates=gates, retain_candidate=all(gates.values()),
                   original_actions_executed=0, actual_camera_progress="unresolved",
                   requests=len(keys()), layouts=len(SEEDS), noise_seeds=12, bootstrap_seed=450,
                   resamples=len(draws))
    return summary, pairs, layout_rows

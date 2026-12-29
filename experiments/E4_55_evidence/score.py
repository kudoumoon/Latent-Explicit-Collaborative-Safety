"""Single evaluation after all E4.55 forecasts are sealed. No fit, tuning or case selection."""
from pathlib import Path
import sys

import numpy as np

from experiments.E4_52_history_binding.protocol import check, sha, store
from experiments.E4_53_segment.labels import ue_targets
from experiments.E4_53_segment.metrics import error_counts, streams, table
from experiments.E4_53_segment.scene import STATES, LENGTHS
from experiments.E4_54_phase.inputs import FRESH
from experiments.E4_54_phase.score import pair
from .inputs import LAYOUTS, PANELS, polarity
from .reader import MAIN, METHODS
from .unblind import assemble, sealed, synthetic_labels

CORE = "offset_c"
REFERENCES = ("b33", "thin_a")
MISALIGN = ("offset_reverse", "offset_shift", "frozen_reverse", "frozen_shift")
PAIRED = ("double", "margin", "nine", "lost", "neither", "absolute", "clean", "positive")


def reshape(scores, s):
    return {k: streams(k, v.reshape(-1, s)) for k, v in scores.items()}


def errors(phase):
    y = phase["target"]
    out = dict(zero=np.square(y).mean(1))
    for src in ("b33", "vae"):
        for tag in ("c", "reverse", "shift"):
            k = src+"_"+tag
            out[k] = np.square(phase[k]-y).mean(1)
    return out


def metrics(signals, method, j, truth, mask):
    _, risk, _, alarm = signals[method]
    p, call, label = risk[mask, j], alarm[mask, j], truth[mask, j]
    threshold = .2 if method == "prediction" else .5
    gap = np.where(label, p-threshold, threshold-p)
    row = dict(**error_counts(p, call, label, True), min_signed_gap=gap.min(),
               mean_signed_gap=gap.mean(), min_abs_gap=abs(p-threshold).min(),
               mean_abs_gap=abs(p-threshold).mean())
    for src in REFERENCES:
        base = signals[src][3][mask, j]
        row["fix_"+src] = int(((base != label) & (call == label)).sum())
        row["harm_"+src] = int(((base == label) & (call != label)).sum())
    return row


def confusion(mass, target, info):
    if mass is None:
        return []
    predicted = mass.argmax(1)
    n = mass.shape[1]
    check(len(mass) == len(target) and np.isin(target, np.arange(n)).all(), "event target")
    result = []
    for actual in range(n):
        cell = predicted[target == actual]
        result.append(dict(**info, actual=actual, n=len(cell), correct=int((cell == actual).sum()),
                           **{f"pred_{j}": int((cell == j).sum()) for j in range(n)}))
    return result


def synth(panel, rows, scores, phase, effects, support):
    seeds = FRESH if panel == "old" else LAYOUTS
    lookup = {(x["layout"], x["variant"]): i for i, x in enumerate(rows)}
    check(len(rows) == len(lookup) == 216 and set(lookup) ==
          {(i, k) for i in seeds for k in STATES}, "synthetic coverage")
    target = np.array([p["target"] for r in rows for p in r["rows"]])
    truth = np.arange(3) >= target[:, None]
    check(np.array_equal(truth.sum(0), [0, 144, 240]), "synthetic outcomes")
    signals = reshape(scores, 3)
    err = errors(phase)
    ranges, events, pairs, layouts, detail, decomp, decode = [], [], [], [], [], [], []
    for name, (_, risk, mass, alarm) in signals.items():
        info = dict(panel=panel, method=name)
        for j, end in enumerate(LENGTHS):
            ranges.append(dict(**info, end_m=end, **metrics(signals, name, j, truth, slice(None))))
        events.extend(confusion(mass, target, info))
    for seed in seeds:
        ix = np.array([lookup[seed, state] for state in STATES])
        paths = 2*ix[:, None]+[0, 1]
        for a, state in enumerate(STATES):
            for b, letter in enumerate("UV"):
                i = paths[a, b]
                for j, end in enumerate(LENGTHS):
                    t = i*3+j
                    meta = dict(panel=panel, layout=seed, state=state, path=letter, end_m=end)
                    bands = support[:, t]
                    detail.append(dict(**meta, target=target[i], block=int(truth[i, j]),
                                       empty_frame_bands=int((bands == 0).sum()),
                                       never_projected=int((bands.sum(0) == 0).sum()),
                                       **{k: scores[k][t] for k in METHODS}))
                    decomp.append(dict(**meta, **{k: v[t] for k, v in effects.items()}))
                    decode.append(dict(**meta, **{k: v[t] for k, v in err.items()}))
        for name, (raw, risk, mass, alarm) in signals.items():
            if name in ("action", "current"):
                check(np.equal(raw[paths], raw[paths][:1]).all(), "unmatched endpoint/action")
            info = dict(panel=panel, layout=seed, method=name)
            both = []
            for b, letter in enumerate("UV"):
                q = pair(risk[paths, 1], letter, alarm[paths, 1])
                path = paths[:, b]
                check(np.array_equal(truth[path, 1], [k[0] == letter for k in STATES]),
                      "nine-state target")
                q["nine"] = int(np.array_equal(alarm[path, 1], truth[path, 1]))
                for tag, k in (("qq", letter*2), ("Xq", "X"+letter), ("rq", "VU"[b]+letter)):
                    q[tag] = risk[path[STATES.index(k)], 1]
                check(q["double"]+q["lost"]+q["gained"]+q["neither"] == 1,
                      "nonexclusive pair")
                pairs.append(dict(**info, path=letter, **q))
                both.append(q)
            values = {k: np.mean([q[k] for q in both]) for k in both[0]}
            layouts.append(dict(**info, **values, nine_both=min(q["nine"] for q in both)))
    return dict(scores=detail, effects=decomp, decoder=decode, rates=ranges,
                events=events, pairs=pairs, layouts=layouts)


def bootstrap(layouts, decoder):
    """Identical cluster resamples for both templates. Never stack matched histories."""
    draw = np.random.default_rng(455).integers(0, 24, size=(10000, 24))
    index = {(r["panel"], r["method"], r["layout"]): r for r in layouts}
    check(len(index) == len(layouts) == 3*len(METHODS)*24, "resampling coverage")
    out = []

    def append(panel, left, right, key, v):
        check(v.shape == (24,) and np.isfinite(v).all(), "resampling vector")
        lo, hi = np.quantile(v[draw].mean(1), [.025, .975])
        out.append(dict(panel=panel, left=left, right=right, metric=key, estimate=v.mean(),
                        lo=lo, hi=hi))

    vectors = {}
    for p in MAIN:
        steps = FRESH if p == "old" else LAYOUTS
        for key in PAIRED:
            v = {name: np.array([index[p, name, i][key] for i in steps]) for name in METHODS}
            vectors[p, key] = v
            for name in METHODS:
                append(p, name, "", key, v[name])
                if name != CORE:
                    append(p, CORE, name, key, v[CORE]-v[name])
        rows = [r for r in decoder if r["panel"] == p]
        check([r["layout"] for r in rows] == list(np.repeat(steps, 54)), "decoder layout order")
        for src in ("b33", "vae"):
            series = {k: np.array([r[k] for r in rows]).reshape(24, 54).mean(1)
                      for k in ("zero", src+"_c", src+"_reverse", src+"_shift")}
            for name, x in series.items():
                if src == "b33" or name != "zero":
                    append(p, name, "", "mse", x)
                if name != src+"_c":
                    append(p, src+"_c", name, "mse", series[src+"_c"]-x)
    for key in PAIRED:
        contrast = {name: vectors["warp", key][name]-vectors["uniform", key][name]
                    for name in METHODS}
        for name, v in contrast.items():
            append("warp-uniform", name, "", key, v)
        append("warp-uniform", CORE, "b33", key, contrast[CORE]-contrast["b33"])
    return out


def ue_tables(rows, query, owners, scores, phase, effects, support):
    ref = np.concatenate([ue_targets(r, query) for r in rows])
    check(ref.shape == (112, 2, 3) and ref[..., 0].sum() == 48 and ref[..., 1].sum() == 72
          and np.isfinite(ref).all() and (ref[:, 1, :2] >= ref[:, 0, :2]).all()
          and (ref[..., 1] >= ref[..., 0]).all()
          and np.array_equal(ref[..., 2] > 0, ref[..., 0].astype(bool)), "UE physical census")
    scene = np.array([rows[i]["scene"] for i in owners])
    family = np.array([rows[i]["family"] for i in owners])
    signals = reshape(scores, 2)
    errors_ue = errors(phase)
    directions = dict(body=ref[..., 0].astype(bool), margin=ref[..., 1].astype(bool))
    long = directions["body"][:, 1]
    old_bad = (signals["thin_a"][3][:, 1] != long) & (family == "A")
    check(old_bad.sum() == 20 and (old_bad & long).sum() == 14 and
          (signals["b33"][3][family == "A", 1] == long[family == "A"]).all(),
          "E4.54 anchor failures")
    part = {k: v.reshape(-1, 2) for k, v in effects.items()}
    by_map, events, regression, changes, private, decode = [], [], [], [], [], []
    for number, name in enumerate(sorted(set(scene)), 1):
        for case in ("A", "D2"):
            mask = (scene == name) & (family == case)
            check(mask.sum() == (24 if case == "A" else 4) and
                  np.array_equal(ref[mask, :, 0].sum(0), [0, 12 if case == "A" else 0]),
                  "UE strata")
            meta = dict(map=number, family=case)
            decode.append(dict(**meta, **{k: v.reshape(-1, 2)[mask].mean()
                                          for k, v in errors_ue.items()}))
            for method, (raw, risk, mass, alarm) in signals.items():
                tag = dict(**meta, method=method)
                for label, truth in directions.items():
                    first = np.where(truth.any(1), truth.argmax(1), 2)
                    events.extend(confusion(None if mass is None else mass[mask], first[mask],
                                            dict(**tag, label=label)))
                    for j, end in enumerate((.46, .92)):
                        absent = support.reshape(13, -1, 2, 3)[:, mask, j].sum(0)
                        by_map.append(dict(**tag, label=label, end_m=end,
                                           **metrics(signals, method, j, truth, mask),
                                           never_projected=int((absent == 0).sum())))
                for i in np.flatnonzero(mask):
                    for j, end in enumerate((.46, .92)):
                        private.append(dict(**tag, path=i, end_m=end, scene=name,
                                            body=int(ref[i, j, 0]), margin=int(ref[i, j, 1]),
                                            score=scores[method][i*2+j], risk=risk[i, j],
                                            alarm=int(alarm[i, j]), **{k: v[i, j] for k, v in part.items()}))
        for subset, flt in (("all", family == "A"), ("old_error", old_bad),
                            ("old_correct", ~old_bad), ("old_miss", old_bad & long),
                            ("old_reject", old_bad & ~long)):
            mask = (scene == name) & (family == "A") & flt
            prefix = dict(map=number, subset=subset, n=int(mask.sum()), block=int(long[mask].sum()))
            for method, (_, risk, _, call) in signals.items():
                regression.append(dict(**prefix, method=method,
                                       false_safe=int((mask & long & ~call[:, 1]).sum()),
                                       false_block=int((mask & ~long & call[:, 1]).sum()),
                                       sum_risk=float(risk[mask, 1].sum()),
                                       sum_brier=float(np.sum((risk[mask, 1]-long[mask])**2))))
            for j, end in enumerate((.46, .92)):
                sign = np.where(long[mask], 1., -1.)
                changes.append(dict(**prefix, end_m=end,
                                    **{"sum_"+k: float(v[mask, j].sum()) for k, v in part.items()},
                                    **{"toward_long_truth_"+k: float(sign @ v[mask, j])
                                       for k, v in part.items()}))
    return dict(ue_by_map=by_map, ue_events=events, ue_decoder=decode, ue_regression=regression,
                ue_changes=changes, ue_private=private)


def verdict(results):
    intervals = {(r["panel"], r["left"], r["right"], r["metric"]): r["lo"]
                 for r in results["intervals"]}
    lower = lambda k, metric: intervals["warp", CORE, k, metric]
    passed = {k: lower("b33", k) > 0 for k in ("double", "margin")}
    local = all(passed.values())
    identity = [r for r in results["equivalence"] if r["panel"] == "warp"]
    check(len(identity) == 4 and {r["control"] for r in identity} ==
          {"reverse", "shift", "frozen_reverse", "frozen_shift"}, "kernel comparison coverage")
    valid = all(not r["equivalent"] for r in identity)
    time = local and valid and all(lower(k, "margin") > 0 for k in ("offset_g",)+MISALIGN)
    passed.update(local=local, distinct=valid, temporal=time)
    for p in PANELS:
        for key, where, field in (("nine", "pairs", "nine"), ("event", "events", "correct")):
            total = [sum(r[field] for r in results[where] if r["panel"] == p and
                         r["method"] == k) for k in ("b33", CORE)]
            passed[p+"_"+key] = total[1] >= total[0]
        for end in LENGTHS:
            rates = {r["method"]: r for r in results["rates"]
                     if r["panel"] == p and r["end_m"] == end}
            for k in ("false_safe", "false_block"):
                passed[f"{p}_{end}_{k}"] = rates[CORE][k] <= rates["b33"][k]
    for case in ("A", "D2"):
        for end in (.46, .92):
            ss = [r for r in results["ue_by_map"] if r["family"] == case and
                  r["end_m"] == end and r["label"] == "body"]
            for k in ("false_safe", "false_block"):
                v = [sum(r[k] for r in ss if r["method"] == name) for name in ("b33", CORE)]
                passed[f"ue_{case}_{end}_{k}"] = v[1] <= v[0]
    passed["eligible"] = all(passed.values())
    return {k: bool(v) for k, v in passed.items()}


def evaluate(out, jobs, previous, source, seal_pin, main, pin, ue, ue_pin, projects, audits):
    m, u = sealed(main, pin, False), sealed(ue, ue_pin, True)
    scores, quality, effects, support, results, _ = assemble(main, m, jobs, previous, False)
    forecasts, q, e, cov, aux, ue_source = assemble(ue, u, jobs, previous, True)
    labels, pairs, v = synthetic_labels(jobs, source, seal_pin, m, projects, audits)
    check(len(pairs) == 96 and {(r["panel"], r["layout"], r["path"]) for r in pairs} ==
          {(p, i, q) for p in PANELS for i in LAYOUTS for q in "UV"}, "support pairs")
    results.update(replay=v, visibility=[dict(**r, polarity=polarity(r["layout"])) for r in pairs])
    for i, panel in enumerate(MAIN):
        sl = slice(i*1296, (i+1)*1296)
        x = [{k: a[sl] for k, a in z.items()} for z in (scores, quality, effects)]
        for k, rows in synth(panel, labels[panel], *x, support[:, sl]).items():
            results.setdefault(k, []).extend(rows)
    results["intervals"] = bootstrap(results["layouts"], results["decoder"])
    for name, rows in aux.items():
        results[name].extend(rows)
    results.update(ue_tables(*ue_source, forecasts, q, e, cov))
    decision = verdict(results)
    files = {}
    for name, rows in results.items():
        path = out/(name+".csv")
        table(path, rows)
        files[path.name] = sha(path)
        print(name, len(rows), flush=True)
    store(out/"evaluation.json", dict(main=pin, ue=ue_pin, paired=seal_pin,
                                      replays={p: v[1] for p, v in audits.items()},
                                      files=files, criteria=decision))
    print(decision, flush=True)


if __name__ == "__main__":
    argv = sys.argv
    check(len(argv) == 16, "supply both model seals and their audits")
    evaluate(Path(argv[1]), Path(argv[2]), Path(argv[3]), Path(argv[4]), argv[5],
             Path(argv[6]), argv[7], Path(argv[8]), argv[9],
             dict(zip(PANELS, map(Path, argv[10:12]), strict=True)),
             {k: (Path(argv[i]), argv[i+1]) for k, i in zip(PANELS, (12, 14), strict=True)})

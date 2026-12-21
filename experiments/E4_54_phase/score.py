"""Unblind only sealed predictions. Resample entire matched layouts."""
from pathlib import Path
import sys

import numpy as np

from experiments.E4_52_history_binding.protocol import check, sha, store
from experiments.E4_53_segment.audit import read
from experiments.E4_53_segment.labels import reference, role, ue_targets
from experiments.E4_53_segment.metrics import error_counts, layout_record, streams, table
from experiments.E4_53_segment.scene import STATES
from .inputs import FRESH, original
from .reader import METHODS, features


def load(path):
    with np.load(path, allow_pickle=False) as v:
        return dict(v)


def assemble(model_root, pin, test, feature_pin):
    check(sha(model_root/"models.json") == pin and (model_root/"exit").read_text().strip() == "0",
          "reader incomplete or changed")
    model = read(model_root/"models.json")
    ue = model["panel"] == "ue"
    data, entries = features(test, feature_pin, "ue" if ue else "fresh")
    start, s = (0, 2) if ue else (216, 3)
    uids = [v[1] for v in entries]
    check((model["train_project"] if ue else model["test_project"]) == feature_pin
          and data["inputs"] == model["inputs"] and model["entries"][start:] == uids
          and len(set(model["entries"])) == len(model["entries"]), "project identity")
    counts, support = [], []
    for root, uid, hashes in entries:
        path = root/(uid+".npz")
        check(sha(path) == hashes[0], "support changed")
        with np.load(path, allow_pickle=False) as z:
            counts.append(len(z["action"]))
            support.append(z["support"])
    owners = np.repeat(np.arange(len(entries)), counts)
    obs = np.repeat(owners, s)
    check(len(obs) == (224 if ue else 1296) and (ue or set(counts) == {2}), "incomplete paths")
    allocation = np.zeros(len(obs), dtype=int)
    scores = {name: np.full(len(obs), np.nan) for name in METHODS}
    phases, memberships = {}, {}
    for fold, report in model["reports"].items():
        for filename, expected in report["files"].items():
            check(sha(model_root/filename) == expected, "changed prediction artifact")
        binding = load(model_root/(fold+".rows.npz"))
        keys = [row.tobytes().decode() for row in binding["uid"]]
        train, test_h = binding["train_h"], binding["test_h"]
        memberships[fold] = (train, test_h)
        check(keys == model["entries"] and not np.intersect1d(train, test_h).size
              and (len(train), len(test_h), len(binding["train"]), int(binding["y"].sum())) ==
              ((24, 16, 96, 24) if ue else (216, 216, 1152, 240)), "split census")
        all_obs = np.repeat(binding["owners"], s)
        take = binding["test"]
        check(np.array_equal(all_obs[start*2*s:]-start, obs)
              and np.isin(all_obs[binding["train"]], train).all()
              and np.array_equal(take, np.flatnonzero(np.isin(all_obs, test_h))), "wrong rows")
        at = take-start*2*s
        check((at >= 0).all(), "old row evaluated")
        allocation[at] += 1
        raw = load(model_root/(fold+".primary.npz"))
        raw.update(load(model_root/(fold+".controls.npz")))
        check(set(raw) == set(METHODS), "unregistered method")
        for name in METHODS:
            check(raw[name].shape == at.shape, "score coverage")
            scores[name][at] = raw[name]
        for name, values in load(model_root/(fold+".phase.npz")).items():
            if name not in phases:
                phases[name] = np.full((len(obs), 27), np.nan)
            phases[name][at] = values
    check((allocation == 1).all() and all(np.isfinite(v).all() for v in phases.values())
          and all(((0 <= v) & (v <= 1)).all() for v in scores.values()), "prediction coverage")
    return (model, data, uids, {k: a.reshape(-1, s) for k, a in scores.items()},
            memberships, phases, owners, np.concatenate(support, axis=1))


def phase_errors(phases):
    """Per segment, including zero-support bands. Keep units in squared RGB/255."""
    values = {}
    y, ref = phases["color"], phases["coarse"]
    for name in ("b33", "vae"):
        avg = phases[name+"_mean"]
        for suffix in ("align", "mean", "reverse"):
            z = phases[name+"_"+suffix]
            values[name+"_project_"+suffix] = np.square(z-y).mean(1)
            values[name+"_residual_"+suffix] = np.square((z-avg)-(y-ref)).mean(1)
    return values


def pair(near, own, alarm):
    """Two old-to-new off-path configurations and all four negative controls."""
    other = "V" if own == "U" else "U"
    path = "UV".index(own)
    cells = (own+"X", own+other, "XX", "X"+other, other+"X", other+other)
    inputs = [STATES.index(k) for k in cells]
    x = near[inputs, path]
    a, b = x[:2]
    c, d = alarm[inputs[:2], path]
    low, high = min(a, b), max(x[2:])
    return dict(**dict(zip(("qX", "qr", "XX", "Xr", "rX", "rr"), x)),
                hmin=low, lmax=high, margin=low-high, double=int(c and d),
                lost=int(c and not d), gained=int(d and not c), neither=int(not c and not d),
                positive=int(low > high), clean=int(c and d and not alarm[inputs[2:], path].any()),
                change=b-a, absolute=abs(b-a), decline=int(b < a), increase=int(b > a))


def intervals(records, keys):
    check(len(keys) == 24 and len(set(keys)) == 24, "cluster units")
    draw = np.random.default_rng(454).integers(0, 24, size=(10000, 24))
    result = []

    def emit(label, key, v):
        lo, hi = np.quantile(v[draw].mean(1), [.025, .975])
        result.append(dict(comparison=label, metric=key, estimate=v.mean(), lo=lo, hi=hi))

    for name, record in records.items():
        check(set(record) == set(keys), "not all layouts represented")
        for k in record[keys[0]]:
            z = np.array([record[i][k] for i in keys])
            emit(name, k, z)
            if name != "b33_align":
                x = np.array([records["b33_align"][i][k] for i in keys])
                emit("b33_align-minus-"+name, k, x-z)
    return result

def main_scores(folder, rows, scores, phases, support):
    target = np.array([p["target"] for r in rows for p in r["rows"]])
    truth = np.arange(3) >= target[:, None]
    check(np.array_equal(truth.sum(0), [0, 144, 240]), "physical labels")
    lookup = {(r["layout"], r["variant"]): i for i, r in enumerate(rows)}
    indices = {k: [lookup[k, s] for s in STATES] for k in FRESH}
    check(len(lookup) == len(rows) == 216, "layout census")
    errors = phase_errors(phases)
    events, records, pairs, effects, estimate, detail, diagnostics, rates = [], {}, [], [], [], [], [], []
    for seed, ordered in indices.items():
        for i in ordered:
            row = rows[i]
            for side, letter in enumerate("UV"):
                path = 2*i+side
                for j, end in enumerate((.4, .6, .8)):
                    meta = dict(layout=seed, state=row["variant"], path=letter, end_m=end)
                    bands = support[:, path, j]
                    detail.append(dict(**meta, target=target[path], block=int(truth[path, j]),
                                       empty_frame_bands=int((bands == 0).sum()),
                                       never_projected=int((bands.sum(0) == 0).sum()),
                                       **{m: scores[m][path, j] for m in METHODS}))
                    diagnostics.append(dict(**meta, **{k: v[path*3+j] for k, v in errors.items()}))
    for method, value in scores.items():
        raw, risk, mass, alarm = streams(method, value)
        records[method] = {}
        for j, end in enumerate((.4, .6, .8)):
            rates.append(dict(method=method, end_m=end,
                              **error_counts(risk[:, j], alarm[:, j], truth[:, j], True)))
        if mass is not None:
            predicted = mass.argmax(1)
            for actual in range(4):
                cell = predicted[target == actual]
                events.append(dict(method=method, actual=actual, n=len(cell),
                                   **{f"pred_{j}": int((cell == j).sum()) for j in range(4)}))
        for seed, ordered in indices.items():
            paths = np.array(ordered)[:, None]*2 + [0, 1]
            if method in ("action", "current"):
                check(np.equal(raw[paths], raw[paths][:1]).all(), "unmatched action or endpoint")
            rates9, cells = layout_record(raw[paths], None if mass is None else mass[paths])
            meta = dict(layout=seed, method=method)
            effects.extend(dict(**meta, **cell) for cell in cells)
            items = []
            for letter in "UV":
                q = pair(risk[paths, 1], letter, alarm[paths, 1])
                other = "V" if letter == "U" else "U"
                cover = [np.array(rows[lookup[seed, letter+b]]["visible"])[:, 0] for b in ("X", other)]
                pairs.append(dict(**meta, path=letter, equal_near=int(np.array_equal(*cover)), **q))
                items.append(q)
            values = {"local_"+k: v for k, v in rates9.items()}
            values.update({k: np.mean([q[k] for q in items]) for k in items[0]})
            records[method][seed] = values
            estimate.append(dict(**meta, **values))
    ci = intervals(records, FRESH)
    # One entry per layout for the decoder audit as well.
    draws = np.random.default_rng(454).integers(0, 24, size=(10000, 24))
    for source in ("b33", "vae"):
        for endpoint in ("project", "residual"):
            prefix = source+"_"+endpoint+"_"
            cells = {k: np.array([r[prefix+k] for r in diagnostics]).reshape(24, 54).mean(1)
                     for k in ("align", "mean", "reverse")}
            for name, v in {**cells, "align-minus-mean": cells["align"]-cells["mean"],
                            "align-minus-reverse": cells["align"]-cells["reverse"]}.items():
                lo, hi = np.quantile(v[draws].mean(1), [.025, .975])
                ci.append(dict(comparison=prefix+name, metric="mse", estimate=v.mean(), lo=lo, hi=hi))
    return dict(scores=detail, decoder=diagnostics, pairs=pairs, effects=effects, events=events,
                layouts=estimate, intervals=ci, rates=rates)


def ue_scores(rows, scores, phases, owners, support, query):
    ref = np.concatenate([ue_targets(r, query) for r in rows])
    check(ref.shape == (112, 2, 3) and ref[..., 0].sum() == 48 and ref[..., 1].sum() == 72,
          "UE physical and margin census")
    check(np.array_equal(ref[..., 2] > 0, ref[..., 0].astype(bool)), "displacement disagreement")
    scene = np.array([rows[i]["scene"] for i in owners])
    family = np.array([rows[i]["family"] for i in owners])
    errors = phase_errors(phases)
    logs, detail, projection = [], [], []
    for number, name in enumerate(sorted(set(scene)), 1):
        for case in ("A", "D2"):
            mask = (scene == name) & (family == case)
            check(mask.sum() == (24 if case == "A" else 4), "map census")
            meta = dict(map=number, family=case)
            projection.append(dict(**meta, **{k: v.reshape(-1, 2)[mask].mean()
                                               for k, v in errors.items()}))
            for method, value in scores.items():
                raw, risk, _, alarm = streams(method, value)
                threshold = .2 if method == "prediction" else .5
                for j, end in enumerate((.46, .92)):
                    p = risk[mask, j]
                    for k, label in enumerate(("body", "margin")):
                        truth = ref[mask, j, k].astype(bool)
                        distance = np.where(truth, p-threshold, threshold-p)
                        logs.append(dict(**meta, method=method, end_m=end, label=label,
                                         **error_counts(p, alarm[mask, j], truth, True),
                                         min_signed_gap=distance.min(), mean_signed_gap=distance.mean(),
                                         min_abs_gap=abs(p-threshold).min(),
                                         mean_abs_gap=abs(p-threshold).mean(),
                                         never_projected=int((support[:, mask, j].sum(0) == 0).sum())))
                    for i in np.flatnonzero(mask):
                        detail.append(dict(**meta, scene=name, path=i, end_m=end, method=method,
                                           source_score=value[i, j], segment_signal=raw[i, j],
                                           risk=risk[i, j], call=int(alarm[i, j]),
                                           body=int(ref[i, j, 0]), margin=int(ref[i, j, 1])))
    return dict(ue_by_map=logs, ue_private=detail, ue_decoder=projection)


def evaluate(out, folder, label_pin, test, project_pin, model_root, model_pin):
    model, data, uids, scores, members, aux, owners, support = assemble(
        model_root, model_pin, test, project_pin)
    panel = data["panel"]
    receipt = read(folder/"seal.json")
    check(sha(folder/"private.json") == receipt["labels"] == label_pin and
          sha(folder/"pack/index.json") == receipt["inputs"] == data["inputs"], "truth binding")
    if panel == "fresh":
        check(set(members) == {"train"} and np.array_equal(members["train"][0], np.arange(216))
              and np.array_equal(members["train"][1], np.arange(216, 432)), "new layout split")
        private = read(folder/"private.json")
        check(set(uids) == set(private), "new labels")
        result = main_scores(out, [private[k] for k in uids], scores, aux, support)
    else:
        original(folder, "s53aue")
        rows, folds, query = reference(folder/"pack", dict(panel="ue", entries=uids,
                                                           inputs=data["inputs"]), receipt)
        check(set(folds) == set(members) and model["truth"] == label_pin, "fold binding")
        for fold, (train, held) in members.items():
            tags = np.array([role(r, fold, folds) for r in rows])
            check(np.array_equal(held, np.flatnonzero(tags == "test")) and
                  np.array_equal(train, np.flatnonzero((tags == "train") &
                                                      [r["family"] == "A" for r in rows])),
                  "held-out maps")
        result = ue_scores(rows, scores, aux, owners, support, query)
    hashes = {}
    for name, rows in result.items():
        file = out/(name+".csv")
        table(file, rows)
        hashes[file.name] = sha(file)
        print(name, len(rows), flush=True)
    store(out/"evaluation.json", dict(panel=panel, models=model_pin, projection=project_pin,
                                      labels=label_pin, files=hashes))


if __name__ == "__main__":
    a = sys.argv
    evaluate(Path(a[1]), Path(a[2]), a[3], Path(a[4]), a[5], Path(a[6]), a[7])

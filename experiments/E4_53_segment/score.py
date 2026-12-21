"""Rejoin held-out predictions by role, then perform the predeclared audit."""
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np

from experiments.E4_52_history_binding.protocol import check, sha, store
from .audit import read
from .labels import reference, role, ue_targets
from .metrics import error_counts, intervals, layout_record, physical, streams, table
from .reader import METHODS, SHIFTS, data
from .scene import LAYOUTS, STATES


def rejoin(model, path, phase, rows, folds, features):
    s = features[0]["action"].shape[1]
    owners = np.repeat(np.arange(len(rows)), [len(v["action"]) for v in features])
    obs = np.repeat(owners, s)
    scores = {}
    xy = np.full((len(rows), 2, 2), np.nan)
    assigned = np.zeros(len(rows), dtype=int)
    assigned_fold = {}
    for label, report in model["reports"].items():
        fold = label if folds else int(label)
        for name, digest in report["files"].items():
            check(sha(path/name) == digest, "model drift")
        with np.load(path/f"weights_{label}.npz", allow_pickle=False) as v:
            roles, held, test_h, train = (v[k] for k in ("roles", "held", "test_h", "train"))
        expect = np.array([role(r, fold, folds) for r in rows])
        check(np.array_equal(roles, expect) and (roles[obs[train]] == "train").all()
              and np.array_equal(held, np.flatnonzero(roles[obs] != "train"))
              and np.array_equal(test_h, np.flatnonzero(roles != "train")), "split binding")
        take = roles[obs[held]] == phase
        hist = roles[test_h] == phase
        check((report["n_train"], report["positive"], int(take.sum())) ==
              ((96, 24, 56) if folds else (768, 160, 216)), "risk set / held census")
        assigned[test_h[hist]] += 1
        assigned_fold.update({i: label for i in test_h[hist]})
        with np.load(path/f"held_{label}.npz", allow_pickle=False) as predictions:
            for name, values in predictions.items():
                if name == "xy":
                    xy[test_h[hist]] = values[hist]
                else:
                    if name not in scores:
                        scores[name] = np.full(len(obs), np.nan)
                    scores[name][held[take]] = values[take]
    expected = set(METHODS)
    if not folds:
        expected.add("swap")
        expected.update(f"other{i}{j}" for i, j in SHIFTS)
    check((assigned == 1).all() and set(scores) == expected and
          all(np.isfinite(r).all() for r in scores.values()), "incomplete or reused split")
    joined = {k: v.reshape(-1, s) for k, v in scores.items()}
    joined["prediction"] = np.concatenate([v["p"] for v in features])
    if not folds:
        check(np.isfinite(xy).all(), "incomplete scene estimate")
        joined["scene"] = physical(xy, [v["action"] for v in features])
    return joined, owners, assigned_fold, xy

def main_scores(folder, joined, rows, features):
    scores, owners, fold, xy = joined
    check(np.array_equal(owners, np.repeat(np.arange(216), 2)), "two paths per history")
    truth = np.array([path["target"] for row in rows for path in row["rows"]])
    physical = np.arange(3) >= truth[:, None]
    check(np.array_equal(physical.sum(0), [0, 144, 240]), "physical census")
    lookup = {(r["layout"], r["variant"]): i for i, r in enumerate(rows)}
    addresses = {k: [lookup[k, state] for state in STATES] for k in LAYOUTS["main"]}
    details, layouts, pairs, rates, events, positions = [], [], [], [], [], []
    records = defaultdict(dict)
    for method, value in scores.items():
        raw, risk, mass, call = streams(method, value)
        for j, tag in enumerate(("start", "near", "far")):
            rates.append(dict(method=method, segment=tag, **error_counts(
                risk[:, j], call[:, j], physical[:, j], method != "scene")))
        if mass is not None:
            predicted = mass.argmax(axis=1)
            for i, event in enumerate(("start", "near", "far", "none")):
                mask = truth == i
                events.append(dict(method=method, event=event, total=int(mask.sum()),
                                   correct=int((predicted[mask] == i).sum()),
                                   **{f"pred_{j}": int((predicted[mask] == j).sum()) for j in range(4)}))
        for key, indices in addresses.items():
            paths = np.array(indices)[:, None]*2 + [0, 1]
            local = raw[paths]
            if method in ("action", "current"):
                check(np.equal(local, local[:1]).all(), "unmatched action or last image")
            values, comparisons = layout_record(local, mass[paths] if mass is not None else None)
            common = dict(method=method, layout=key, fold=fold[indices[0]])
            records[method][key] = values
            pairs.extend([{**common, **r} for r in comparisons])

    shifts = [f"other{i}{j}" for i, j in SHIFTS]
    for key, indices in addresses.items():
        records["other"][key] = {
            col: np.mean([records[tag][key][col] for tag in shifts])
            for col in records[shifts[0]][key]}
        check(len({fold[i] for i in indices}) == 1, "mixed fold within a layout")
        for method, result in records.items():
            record = dict(method=method, layout=key, fold=fold[indices[0]],
                          event_flip="", event_both="")
            layouts.append({**record, **result[key]})
        for i in indices:
            row = rows[i]
            meta = dict(layout=key, variant=row["variant"], fold=fold[i])
            for post in (0, 1):
                x, y = xy[i, post]
                a, b = row["centers"][post]
                positions.append(dict(**meta, post=post, x=x, y=y, true_x=a, true_y=b,
                                      err_m=np.hypot(x-a, y-b)))
            for side, name in enumerate("UV"):
                path = i*2 + side
                coverage = features[i]["support"][:, side].sum(0)
                for j in range(3):
                    details.append(dict(**meta, path=name, segment=j, start_m=(0, .4, .6)[j],
                                        end_m=(.4, .6, .8)[j], first=truth[path],
                                        block=int(physical[path, j]), samples=coverage[j].sum(),
                                        **{k: scores[k][path, j] for k in scores}))
    table(folder/"scores.csv", details)
    table(folder/"centers.csv", positions)
    table(folder/"effects.csv", pairs)
    table(folder/"layouts.csv", layouts)
    table(folder/"intervals.csv", intervals(records, LAYOUTS["main"]))
    table(folder/"rates.csv", rates)
    table(folder/"events.csv", events)


def ue_scores(folder, joined, rows, features, query):
    scores, owners, fold, _ = joined
    ref = np.concatenate([ue_targets(r, query) for r in rows])
    check(ref.shape == (112, 2, 3) and ref[..., 0].sum() == 48 and ref[..., 1].sum() == 72,
          "UE outcomes")
    check(np.array_equal(ref[..., 2] > 0, ref[..., 0].astype(bool)), "UE displacement disagreements")
    group = np.array([rows[i]["family"] for i in owners])
    layout = np.array([rows[i]["layout"] for i in owners])
    direction = np.concatenate([v["action"][:, 0, :2] for v in features])
    coverage = np.concatenate([v["support"].sum(0) for v in features])
    maps = np.array([fold[i] for i in owners])
    evaluated = {key: {r["scene"] for i, r in enumerate(rows) if fold[i] == key} for key in set(maps)}
    check(all(len(group) == 1 for group in evaluated.values()), "map identity")
    evaluated = {k: next(iter(v)) for k, v in evaluated.items()}
    if folder.name == "test":
        check((maps == np.array([rows[i]["scene"] for i in owners])).all(), "held-out map")
    logs, effects, raw_scores = [], [], []
    for name, value in scores.items():
        raw, risk, _, decision = streams(name, value)
        for scene in sorted(set(maps)):
            for family in ["A", "D2"]:
                mask = (group == family) & (maps == scene)
                check(mask.sum() == (24 if family == "A" else 4), "map census")
                for j, length in enumerate([.46, .92]):
                    for ix, label in enumerate(("physical", "margin")):
                        truth = ref[mask, j, ix].astype(bool)
                        logs.append(dict(method=name, test_fold=scene, evaluated_scene=evaluated[scene],
                                         family=family, end_m=length,
                                         label=label, missing_bands=int((coverage[mask, j] == 0).sum()),
                                         displaced=int((ref[mask, j, 2] > 0).sum()),
                                         **error_counts(risk[mask, j], decision[mask, j],
                                                        truth, True)))
                if family == "A":
                    for key in sorted(set(layout[mask])):
                        for sign in (-1, 1):
                            chosen = mask & (layout == key) & (direction[:, 0]*sign > 0)
                            pos = ref[chosen, 1, 0].astype(bool)
                            check(pos.size == 4 and pos.sum() == 2, "matched UE condition")
                            d = raw[chosen, 1][pos].mean() - raw[chosen, 1][~pos].mean()
                            c = risk[chosen, 1][pos].mean() - risk[chosen, 1][~pos].mean()
                            effects.append(dict(method=name, test_fold=scene, layout=key, sign=sign,
                                                raw_delta=d, cumulative_delta=c,
                                                strict=int(d > 0), tie=int(d == 0),
                                                all4_correct=int(np.array_equal(decision[chosen, 1], pos))))
        for k, i in enumerate(owners):
            for j in (0, 1):
                raw_scores.append(dict(method=name, clip=rows[i]["clip"], layout=layout[k],
                                       family=group[k], test_fold=maps[k], path=k, segment=j,
                                       body=int(ref[k, j, 0]), margin=int(ref[k, j, 1]),
                                       error_mm=ref[k, j, 2], raw=raw[k, j], cumulative=risk[k, j],
                                       rejected=int(decision[k, j])))
    table(folder/"private.csv", raw_scores)
    table(folder/"ue_by_map.csv", logs)
    table(folder/"ue_pairs_private.csv", effects)
    summary = []
    for name in scores:
        for scene in sorted(set(maps)):
            cell = [r for r in effects if r["method"] == name and r["test_fold"] == scene]
            check(len(cell) == 6, "map paired effect count")
            summary.append(dict(method=name, test_fold=scene, evaluated_scene=evaluated[scene],
                                total=len(cell), all4_correct=sum(r["all4_correct"] for r in cell),
                                positive=sum(r["strict"] for r in cell),
                                ties=sum(r["tie"] for r in cell),
                                raw_delta=np.mean([r["raw_delta"] for r in cell]),
                                cumulative_delta=np.mean([r["cumulative_delta"] for r in cell])))
    table(folder/"ue_pair_summary.csv", summary)


def evaluate(out, pack, root, pin, model_root, model_pin):
    check((model_root/"exit").read_text().strip() == "0"
          and sha(model_root/"models.json") == model_pin, "model signature")
    model = read(model_root/"models.json")
    index, features = data(root, pin)
    seal = read(pack.parent/"seal.json")
    check(model["features"] == pin and model["truth"] == seal["labels"]
          and model["panel"] == index["panel"], "feature or reference mismatch")
    rows, folds, query = reference(pack, index, seal)
    for phase in ("test", "val"):
        folder = out/phase
        folder.mkdir()
        joined = rejoin(model, model_root, phase, rows, folds, features)
        if folds:
            ue_scores(folder, joined, rows, features, query)
        else:
            main_scores(folder, joined, rows, features)
        print(index["panel"], phase, "scored", len(rows), flush=True)
    files = {str(p.relative_to(out)): sha(p) for p in out.glob("*/*.csv")}
    store(out/"evaluation.json", dict(panel=index["panel"], model=model_pin, features=pin,
                                      files=files))


if __name__ == "__main__":
    evaluate(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4],
             Path(sys.argv[5]), sys.argv[6])

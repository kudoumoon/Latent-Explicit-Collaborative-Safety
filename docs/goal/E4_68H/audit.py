"""Recount archived E4.68-G public summaries. No private files or model runs."""
import argparse
import csv
from hashlib import sha256
import json
from math import isclose
from pathlib import Path
from statistics import mean

ARCHIVE = Path("docs/goal/E4_68G/final")
MANIFEST = "05c05c6040a66370a23b608bc714b301d69bb234c612a55644bc01a55f1ea9d2"
SEEDS = [6801, 6802, 6803]
PARENTS = range(1, 14)
ARMS = ("surface", "depth", "links", "broadcast", "single")
TASKS = ("align1", "map1", "score3", "surface1", "point1", "risk1")


def check(ok, message):
    if not ok:
        raise ValueError(message)


def read_archive(root):
    seal = (root / ARCHIVE / "public.sha256").read_bytes()
    check(sha256(seal).hexdigest() == MANIFEST, "unexpected E4.68-G public manifest")
    pins = {path: h for h, path in (line.split("  ", 1) for line in seal.decode().splitlines())}

    def read(name):
        path = ARCHIVE / "results" / name
        raw = (root / path).read_bytes()
        check(sha256(raw).hexdigest() == pins[str(path)], f"digest mismatch for {path}")
        return raw.decode()

    rows = list(csv.DictReader(read("runs.csv").splitlines()))
    runs = {r["task"]: r["exit"] for r in rows}
    check(len(runs) == len(rows), "duplicate task")
    private = json.loads(read("manifests.json"))
    data = {}
    for task in TASKS:
        name = "g68" + task
        check(runs[name] == "0", f"unsuccessful run {name}")
        data[task] = json.loads(read(name + ".json"))
    mapping, trained = data["map1"], data["surface1"]
    score, point, risk = data["score3"], data["point1"], data["risk1"]
    check(mapping["transport"] == trained["mapper"] == private["g68align1"]["done.json"],
          "different correspondence snapshots")
    check(point["trained"] == risk["trained"] == private["g68surface1"]["done.json"],
          "different G9 checkpoints")
    check(mapping["seeds"] == trained["seeds"] == point["seeds"] == SEEDS, "seed roster")
    check(score["threshold"] == 0.5 and score["targets"] == risk["targets"] ==
          trained["target"] == mapping["target"], "warning settings")
    check(len({data[k]["public"] for k in TASKS if k != "risk1"}) == 1, "public input")
    for name, arm in score["methods"].items():
        check(arm["prediction"] == mapping["files"][name + ".npz"] ==
              private["g68map1"][name + ".npz"], f"prediction seal {name}")
    return data


def warning(r):
    check([r[k] for k in ("n", "block", "free", "contact")] == [1326, 345, 977, 4],
          "warning denominators")
    return {k: r[k] for k in ("missed", "false_free", "false_contact", "brier")}


def local(row):
    return row["local"]["full"]["active"]


def tally(differences):
    return dict(better=sum(d > 0 for d in differences), tied=differences.count(0),
                worse=sum(d < 0 for d in differences))


def g4(data):
    alignment = data["align1"]["results"]
    score = data["score3"]["methods"]
    support = {}
    for category in ("all", "same", "near", "far"):
        counts = {}
        for name in ("hy", "geo"):
            record = alignment[name]
            parents = record["parents"]
            check(len(parents) == 13 and len(record["folds"]) == 4, "alignment roster")
            for field in ("n", "first"):
                values = [p[category][field] for p in parents]
                check(sum(values) == record["oof"][category][field], "OOF correspondence")
                for f, fold in enumerate(record["folds"]):
                    check(sum(values[f::4]) == fold["test"][category][field], "fold order")
            counts[name] = record["oof"][category]["first"]
        check(alignment["hy"]["oof"][category]["n"] == alignment["geo"]["oof"][category]["n"],
              "unequal correspondence denominator")
        support[category] = dict(n=alignment["hy"]["oof"][category]["n"], **counts)

    variants = {}
    for seed in ("ensemble", *SEEDS):
        summary = {}
        for name in ("learned", "geolink"):
            record = score[name if seed == "ensemble" else f"{name}_{seed}"]
            total, values = record["all"], record["parents"]
            check(set(values) == {f"{p:02}" for p in PARENTS}, "parent roster")
            check(sum(local(v)["n"] for v in values.values()) == local(total)["n"] == 78,
                  "active support")
            for k in ("hit4", "joint4"):
                check(sum(local(v)[k] for v in values.values()) == local(total)[k], k)
            for k in ("block", "free", "contact", "missed", "false_free", "false_contact"):
                check(sum(v["risk"][k] for v in values.values()) == total["risk"][k], k)
            summary[name] = {**local(total), **warning(total["risk"])}
        variants[str(seed)] = summary

    parents = []
    for p in PARENTS:
        h, g = [alignment[k]["parents"][p - 1]["all"] for k in ("hy", "geo")]
        l, r = [score[k]["parents"][f"{p:02}"] for k in ("learned", "geolink")]
        check(h["n"] == g["n"] > 0 and local(l)["n"] == local(r)["n"] > 0 and
              l["risk"]["block"] == r["risk"]["block"] > 0, "paired support")
        parents.append(dict(parent=p, fold=(p - 1) % 4, n_points=h["n"], n_active=local(l)["n"],
                            n_block=l["risk"]["block"], first=h["first"] - g["first"],
                            hit4=local(l)["hit4"] - local(r)["hit4"],
                            missed=l["risk"]["missed"] - r["risk"]["missed"],
                            learned=dict(hit4=local(l)["hit4"], missed=l["risk"]["missed"]),
                            geolink=dict(hit4=local(r)["hit4"], missed=r["risk"]["missed"])))
    keys = ("first", "hit4", "missed")
    outcomes = {k: tally([(-1 if k == "missed" else 1) * row[k] for row in parents]) for k in keys}
    folds = [{k: sum(row[k] for row in parents[f::4]) for k in keys} for f in range(4)]
    improved = {k: [row["parent"] for row in parents if (row[k] < 0 if k == "missed"
                    else row[k] > 0)] for k in keys}
    return dict(alignment=support, score=variants, better_parents=improved, outcomes=outcomes,
                delta_by_fold=folds, parents=parents)


def g9(data, metric):
    point = data["point1"]
    zero = point["zero"][metric]
    n = zero["sign_n"]
    den = zero["parent_sign_n"]
    check(len(den) == 13 and sum(den) == n and min(den) > 0, "direction support")
    check(n + zero["ambiguous"] == zero["n"] == zero["all_n"] ==
          point["counts"]["points"] * 3 * (16 if metric == "double" else 34),
          f"{metric} roster")
    summary = {}
    for seed in ("ensemble", *SEEDS):
        arms = {}
        for arm in ARMS:
            name = arm if seed == "ensemble" else f"{arm}_{seed}"
            row = point["methods"][name]["center"][metric]
            check(row["correct"] + row["wrong"] + row["ties"] == n, f"direction counts {name}")
            risk = data["risk1"]["methods"][arm]["mean" if seed == "ensemble" else str(seed)]
            arms[arm] = dict(correct=row["correct"], ties=row["ties"], pct=100 * row["correct"] / n,
                             mae_mm=row["mae_mm"], **warning(risk["scores"]["risk"]))
            if seed == "ensemble":
                hits = row["parent_correct"]
                check(len(hits) == len(row["parent_mm"]) == 13 and sum(hits) == row["correct"]
                      and all(0 <= x <= y for x, y in zip(hits, den)), f"parent counts {arm}")
                check(isclose(mean(row["parent_mm"]), row["mae_mm"]), f"parent error {arm}")
                arms[arm]["macro_pct"] = mean(100 * x / y for x, y in zip(hits, den))
        summary[str(seed)] = arms

    h, d = [point["methods"][k]["center"][metric] for k in ("surface", "depth")]
    rows = []
    for i, size in enumerate(den):
        delta = h["parent_correct"][i] - d["parent_correct"][i]
        rows.append(dict(parent=i + 1, fold=i % 4, n=size, extra_correct=delta,
                         delta_pp=100 * delta / size, delta_mm=h["parent_mm"][i] - d["parent_mm"][i]))

    def compare(subset):
        size = sum(row["n"] for row in subset)
        delta = sum(row["extra_correct"] for row in subset)
        return dict(n=size, extra_correct=delta, delta_pp=100 * delta / size,
                    macro_delta_pp=mean(row["delta_pp"] for row in subset),
                    macro_delta_mm=mean(row["delta_mm"] for row in subset))

    return dict(support={k: zero[k] for k in ("all_n", "ambiguous", "sign_n", "mae_mm")},
                center=summary, outcomes=tally([r["extra_correct"] for r in rows]), parents=rows,
                all=compare(rows), by_fold=[compare(rows[f::4]) for f in range(4)],
                omit_fold=[compare([r for r in rows if r["fold"] != f]) for f in range(4)],
                omit_parent=[compare([r for r in rows if r["parent"] != p]) for p in PARENTS])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."), help="research repository root")
    data = read_archive(parser.parse_args().root)
    result = dict(manifest=MANIFEST, G4=g4(data), G9=g9(data, "double"), G9_delta=g9(data, "delta"))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

"""Private grouping and outcome linkage. Never imported by the window extractor."""
import csv
import os
from pathlib import Path

import numpy as np

from experiments.E4_52_history_binding.protocol import check, sha
from .audit import read
from .pack import UE_DIGEST
from .scene import LAYOUTS, STATES


def ue_reference():
    root = Path(os.environ["UE"])
    check(sha(root/"SHA256SUMS") == UE_DIGEST, "archive identity")
    pins = dict(tuple(s.split("  ", 1))[::-1] for s in (root/"SHA256SUMS").read_text().splitlines())
    for name in ("folds.json", "private/key.csv"):
        check(sha(root/name) == pins[name], "UE reference drift")
    with (root/"private/key.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    by_query = {r["qid"]: r for r in rows}
    check(len(by_query) == len(rows), "duplicate UE query")
    return read(root/"folds.json"), by_query


def ue_targets(row, queries):
    values = []
    for i, query in enumerate(row["query"]):
        v = queries[query]
        check((v["clip"], v["group"], v["family"], v["scene"]) ==
              (row["clip"], row["layout"], row["family"], row["scene"])
              and int(v["command"]) == i and int(v["tick"]) == 12, "UE binding")
        body, margin = (v[k].split("|")[0] for k in ("e4", "margin"))
        check({body, margin} <= {"FREE", "BLOCK"}, "unknown physical state")
        values.append([body == "BLOCK", margin == "BLOCK", float(v["ue_error_mm"])])
    return np.array(values, dtype=float).reshape(-1, 2, 3)


def role(row, fold, reference):
    if not reference:
        index = LAYOUTS["main"].index(row["layout"]) // 4
        return "test" if index == fold else "val" if index == (fold+1) % 6 else "train"
    split = reference[fold]
    found = [k for k in ("train", "val", "test") if row["clip"] in split[k]]
    check(len(found) == 1 and (found[0] == "test") == (fold == row["scene"]), "UE split")
    return found[0]

def reference(pack, index, seal):
    check(sha(pack.parent/"private.json") == seal["labels"]
          and sha(pack/"index.json") == index["inputs"] == seal["inputs"], "reference pins")
    labels = read(pack.parent/"private.json")
    panel = index["panel"]
    check(set(labels) == set(index["entries"]), "reference census")
    rows = [labels[k] for k in sorted(labels)]
    if panel == "main":
        check(len(rows) == 216 and {(r["layout"], r["variant"]) for r in rows}
              == {(i, s) for i in LAYOUTS["main"] for s in STATES}, "layout coverage")
        return rows, {}, {}
    check(panel == "ue" and len(rows) == 64, "formal packets only")
    folds, query = ue_reference()
    check(len(folds) == 4 and len({r["clip"] for r in rows}) == 64, "UE census")
    for fold in folds:
        for scene in folds:
            group = {role(r, fold, folds) for r in rows if r["scene"] == scene}
            check(len(group) == 1, "split scene")
    return rows, folds, query

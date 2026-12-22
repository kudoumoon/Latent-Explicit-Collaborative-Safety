"""Reconstruct E4.55 and integrate the two frozen logits. CPU only."""
import csv
import sys
from pathlib import Path

import numpy as np
from scipy.special import expit

from experiments.E4_52_history_binding.protocol import check, sha, store
from experiments.E4_53_segment.audit import read
from experiments.E4_53_segment.pack import key
from experiments.E4_53_segment.scene import STATES, LENGTHS
from experiments.E4_54_phase.project import save
from experiments.E4_54_phase.reader import features
from experiments.E4_55_evidence.inputs import archive, LAYOUTS
from experiments.E4_55_evidence.reader import arrays, checked, selected
from experiments.E4_55_evidence.unblind import sealed
from .manifest import decoder, previous, PANELS, DIMS
from .paths import Field, interventions


def labels(jobs):
    base, _ = previous(jobs, "s55inputs")
    order = {}
    for panel in PANELS:
        private = base/panel/"private.json"
        check(sha(private) == read(base/"seal.json")["panels"][panel]["labels"], "labels")
        info = read(private)
        for layout in LAYOUTS:
            for state in STATES:
                uid = key("e455/"+panel, f"{layout}-{state}")
                row = info[uid]
                check(row["layout"] == layout and row["variant"] == state, "misbound state")
                order[panel, layout, state] = uid
    check(len(set(order.values())) == 432, "history uniqueness")
    return order


def old_table(name):
    base = Path("docs/goal/E4_55/data")
    check(sha(base/"SHA256SUMS") == "561d91f1eb830b5a88235b661633535995a3a5c15ad83e6919871ee9c5164701",
          "public table list")
    pins = {line.split()[1]: line.split()[0] for line in (base/"SHA256SUMS").read_text().splitlines()}
    check(sha(base/name) == pins[name], "archived CSV")
    with (base/name).open(newline="") as f:
        table = {(r["panel"], int(r["layout"]), r["state"], r["path"], float(r["end_m"])): r
                 for r in csv.DictReader(f) if r["panel"] in PANELS}
    check(len(table) == 2592, "old score count")
    return table


def frozen(older, jobs):
    source, pin = previous(jobs, "s55rmain")
    model = sealed(source, pin, False)
    spec = model["reports"]["train"]
    state = checked(source, "train", "rows", spec)
    coefs = checked(source, "train", "primary_models", spec)
    linked = [x.tobytes().decode() for x in state["uid"]]
    train, train_pin = archive(older, "s54pmain")
    trmeta, rows = features(train, train_pin, "main")
    check(train_pin == model["train_project"] and
          trmeta["fits"]["train"]["sha"] == spec["decoder"], "decoder provenance")
    held = []
    for panel in PANELS:
        root, pp = previous(jobs, "s55p"+panel)
        meta, entries = features(root, pp, "fresh")
        check(pp == model["projects"][panel] and meta["inputs"] == model["inputs"][panel],
              "held references")
        held += entries
    ids = [u for _, u, _ in held]
    check(len(set(ids)) == len(ids) == 432 and linked == model["entries"]
          and linked[:216] == [u for _, u, _ in rows] and linked[432:] == ids, "row binding")
    check(np.array_equal(state["test"], np.arange(1296, 5184)) and
          len(np.unique(state["train"])) == len(state["train"]) == 1152
          and state["train"].min() >= 0 and state["train"].max() < 1296, "risk set changed")
    take = np.r_[state["train"], np.arange(1296, 3888)]
    blobs = selected(rows+held, False)
    h, aux = arrays(blobs, "b33", decoder(older), take)
    actions = np.concatenate([v["action"] for v in blobs]).reshape(-1, 4)[take]
    del blobs
    n = len(state["train"])
    h_test, c_test = h[n:], aux["c"][n:]
    base = Field(h[:n], h_test, coefs["alpha_b33"], (actions[:n], actions[n:]))
    offset = Field(aux["c"][:n], c_test, coefs["alpha_offset_c"])
    audit = {}
    for name, val in [("gram_b33", base.gram), ("gram_offset_c", offset.gram),
                      ("col_offset_c", offset.col), ("grand_offset_c", offset.grand),
                      ("mean_offset_c", offset.mean), ("rms_offset_c", offset.scale)]:
        audit[name] = float(abs(coefs[name]-val).max())
        check(audit[name] < 1e-8, "basis mismatch "+name)
    return ids, (base, offset), (h_test, c_test), audit


def join(jobs, ids, fields):
    lookup = labels(jobs)
    effects = old_table("effects.csv")
    scores = old_table("scores.csv")
    index = {v: i for i, v in enumerate(ids)}
    expected, probability = np.empty((2, 2592)), np.empty((2, 2592))
    target = np.empty(2592, dtype=np.int16)
    truth = np.empty_like(target)
    for key3, uid in lookup.items():
        for k, q in enumerate("UV"):
            for j, length in enumerate(LENGTHS):
                i = 6*index[uid]+3*k+j
                entry = key3+(q, length)
                e, s = effects[entry], scores[entry]
                expected[:, i] = (float(e["base"]), float(e["base"])+float(e["offset"]))
                probability[:, i] = float(s["b33"]), float(s["offset_c"])
                target[i], truth[i] = int(s["target"]), int(s["block"])
                check(truth[i] == int(target[i] <= j), "event truth")
    logit = np.array([fields[0].scores, fields[0].scores+fields[1].scores])
    pred = expit(logit)
    def prefix(h):
        return (1.-np.cumprod(1.-h.reshape(2, -1, 3), axis=-1)).reshape(h.shape)
    check(abs(logit-expected).max() < 1e-7 and abs(pred-probability).max() < 2e-6 and
          np.array_equal(prefix(pred) >= .5, prefix(probability) >= .5), "old scores changed")
    rows = []
    for panel in PANELS:
        for layout in LAYOUTS:
            for k, q in enumerate("UV"):
                for r in interventions(panel, layout, q):
                    for j in range(3):
                        lt, rt = (6*index[lookup[panel, layout, r[side]]]+3*k+j
                                  for side in ("before", "after"))
                        live = int(j <= min(target[lt], target[rt]))
                        rows.append(dict(**r, segment=j, left=lt, right=rt, at_risk=live,
                                         y0=int(truth[lt]), y1=int(truth[rt])))
    check(len(rows) == 3456, "contrast census")
    audit = dict(logit=abs(logit-expected).max(1).tolist(),
                 score=abs(pred-probability).max(1).tolist(), count=2592)
    return rows, audit, logit, prefix(pred)


def integrate(out, fields, design, rows):
    i, j = (np.array([r[k] for r in rows]) for k in ("left", "right"))
    errors = {}
    for f, x, name in zip(fields, design, ("base", "offset"), strict=True):
        path = out/(name+".npy")
        delta = out/(name+"_error.npy")
        check(not path.exists() and not delta.exists(), "gradient path occupied")
        mat, outer = [np.lib.format.open_memmap(file, mode="w+", dtype=np.float64,
                                               shape=(len(rows), x.shape[1]))
                      for file in (path, delta)]
        audit = []
        for start in range(0, len(rows), 96):
            sl = slice(start, start+96)
            mat[sl], outer[sl], ab, close = f.dual(x, i[sl], j[sl])
            audit.append([float(ab.max()), float(close.max())])
            check(max(audit[-1]) < 1e-7, "integration accuracy")
        mat.flush()
        outer.flush()
        del mat, outer
        errors[name] = np.max(audit, axis=0).tolist()
        print("integrated", name, len(rows), errors[name], flush=True)
    return errors


def main(out, older, jobs):
    ids, fields, design, gram = frozen(older, jobs)
    print("sealed kernel reproduction", gram, flush=True)
    rows, audit, logit, risk = join(jobs, ids, fields)
    print("score reproduction", audit, flush=True)
    store(out/"pairs.json", rows)
    save(out/"points.npz", dict(features=np.column_stack(design), logit=logit, risk=risk))
    error = integrate(out, fields, design, rows)
    names = ["base.npy", "offset.npy", "base_error.npy", "offset_error.npy",
             "points.npz", "pairs.json"]
    store(out/"gradients.json", dict(ids=ids, widths=DIMS, parent=previous(jobs, "s55rmain")[1],
                                      gram=gram, score=audit, error=error,
                                      files={p: sha(out/p) for p in names}))


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))

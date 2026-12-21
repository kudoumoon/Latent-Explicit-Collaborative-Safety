"""Verify the two prediction runs and their ancestors before linking labels."""
from pathlib import Path

import numpy as np

from experiments.E4_52_history_binding.protocol import check, sha
from experiments.E4_53_segment.audit import read
from experiments.E4_53_segment.labels import reference, role
from experiments.E4_53_segment.metrics import streams
from experiments.E4_53_segment.reader import fit_indices, training_outcomes
from experiments.E4_54_phase.inputs import original
from .inputs import PANELS, archive
from .reader import CONTROLS, MAIN, METHODS, PARENT, PRIMARY, REUSE, checked


def job(jobs, tag):
    return Path((jobs/tag/"run").read_text().strip()).resolve(strict=True)


def verified(folder, pin, name):
    check((folder/"exit").read_text().strip() == "0" and sha(folder/name) == pin,
          "sealed job " + name)
    return read(folder/name)


def sealed(root, pin, ue):
    model = verified(root, pin, "models.json")
    check(model["panel"] == ("ue" if ue else "main") and
          len(model["reports"]) == (4 if ue else 1) and
          sha(root/"primary.json") == model["primary"], "model seal")
    primary = read(root/"primary.json")
    check(primary.keys() == model["reports"].keys(), "primary coverage")
    for fold, rep in model["reports"].items():
        check({fold+"."+t+".npz" for t in ("rows", "effects", "primary", "primary_models")}
              == set(primary[fold]["files"]), "early seal manifest")
        check(set(rep["files"]) ==
              {fold+"."+t+".npz" for t in ("rows", "effects", "primary", "primary_models",
                                             "controls", "controls_models", "phase")},
              "prediction manifest")
        check(all(rep["files"][k] == v for k, v in primary[fold]["files"].items()), "primary drift")
        for name, expected in rep["files"].items():
            check(sha(root/name) == expected, "changed prediction")
    return model


def restore(archive_root, prior, fold, scores, s, n, number):
    ref = {}
    for part in ("primary", "controls"):
        ref.update(checked(archive_root, fold, part, prior["reports"][fold]))
    log = []
    for name in PARENT:
        a = scores[name][:n].reshape(-1, s)
        b = ref[REUSE.get(name, name)].reshape(-1, s)
        _, r, _, alarm = streams(name, a)
        _, old, _, call = streams(name, b)
        diff = float(np.max(np.abs(a-b)))
        delta = float(np.max(np.abs(r-old)))
        changed = int((call != alarm).sum())
        check(a.shape == b.shape and max(diff, delta) <= 2e-6 and changed == 0,
              "E4.54 reproduction " + name)
        log.append(dict(panel="ue" if s == 2 else "old", fold=number, method=name,
                        n=int(a.size), raw_max=diff, risk_max=delta, changed=changed))
    return log


def origins(model, jobs, previous, ue):
    tag = "ue" if ue else "main"
    source = job(previous, "s53a"+tag)
    original(source, "s53a"+tag)
    receipt = read(source/"seal.json")
    train, pin = archive(jobs, "s54p"+tag)
    desc = read(train/"project.json")
    parent, parent_pin = archive(jobs, "s54rue" if ue else "s54rnew")
    prior = read(parent/"models.json")
    ids = model["entries"]
    first = 64 if ue else 216
    check(parent_pin == model["prior"] and pin == model["train_project"] == prior["train_project"]
          and prior["entries"] == ids[:len(prior["entries"])] and
          receipt["labels"] == prior["truth"] and receipt["inputs"] == desc["inputs"]
          and sorted(desc["files"]) == ids[:first]
          and set(model["reports"]) == set(desc["fits"]) == set(prior["reports"]),
          "ancestor manifests")
    rows, folds, query = reference(source/"pack", dict(panel=tag, inputs=desc["inputs"],
                                                      entries=ids[:first]), receipt)
    if ue:
        check(model["projects"]["ue"] == pin and model["inputs"]["ue"] == desc["inputs"],
              "UE model provenance")
    else:
        f, p = archive(jobs, "s54pfresh")
        check(model["projects"]["old"] == p == prior["test_project"] and
              model["inputs"]["old"] == read(f/"project.json")["inputs"] == prior["inputs"],
              "E4.54 old test provenance")
    return parent, prior, rows, folds, query, desc


def assemble(root, model, jobs, previous, ue):
    parent, prior, rows, folds, query, desc = origins(model, jobs, previous, ue)
    ids = model["entries"]
    check(len(ids) == len(set(ids)) == (64 if ue else 864), "nonunique histories")
    s, skip, count = (2, 0, 224) if ue else (3, 1296, 3888)
    allocation = np.zeros(count, dtype=int)
    scores = {k: np.full(count, np.nan) for k in METHODS}
    quality, effects = {}, {}
    replications, fits, cov, kernels, identity = [], [], [], [], []
    owners = None
    support = np.full((13, count, 3), -1, dtype=np.int64)
    panel = "ue" if ue else "main"
    for number, (fold, rep) in enumerate(sorted(model["reports"].items()), 1):
        stat = dict(panel=panel, fold=number)
        state = checked(root, fold, "rows", rep)
        obs = np.repeat(state["owners"], s)
        if owners is not None:
            check(np.array_equal(owners, state["owners"]), "path identity across folds")
        owners = state["owners"]
        if ue:
            tags = np.array([role(r, fold, folds) for r in rows])
            train = np.flatnonzero((tags == "train") & [r["family"] == "A" for r in rows])
            held = np.flatnonzero(tags == "test")
            counts = [len(r["query"])//2 for r in rows]
        else:
            train, held = np.arange(216), np.arange(216, 864)
            counts = [2]*864
        check([v.tobytes().decode() for v in state["uid"]] == ids and
              np.array_equal(owners, np.repeat(np.arange(len(counts)), counts)) and
              np.array_equal(state["train_h"], train) and np.array_equal(state["test_h"], held)
              and sorted(ids[i] for i in train) == desc["fits"][fold]["training"]
              and desc["fits"][fold]["sha"] == rep["decoder"], "split and decoder binding")
        targets = training_outcomes(rows, train, query)
        tr, y = fit_indices(targets, np.flatnonzero(np.isin(owners, train)), s)
        check(np.array_equal(tr, state["train"]) and np.array_equal(y, state["y"])
              and np.array_equal(state["test"], np.flatnonzero(np.isin(obs, held))),
              "label or row mismatch")
        take = state["test"]-skip
        check(len(take) == (56 if ue else 3888) and len(np.unique(take)) == len(take)
              and min(take) >= 0 and max(take) < count, "test census")
        allocation[take] += 1
        raw = {}
        for part, names in (("primary", PRIMARY), ("controls", CONTROLS)):
            vals = checked(root, fold, part, rep)
            check(set(vals) == set(names), "method drift")
            raw.update(vals)
        for k, v in raw.items():
            check(v.shape == take.shape and ((v >= 0) & (v <= 1)).all(), "prediction range")
            scores[k][take] = v
        phase = checked(root, fold, "phase", rep)
        support[:, take] = phase.pop("support")
        for dest, src in ((quality, phase), (effects, checked(root, fold, "effects", rep))):
            for k, vals in src.items():
                if k not in dest:
                    dest[k] = np.full((count, *vals.shape[1:]), np.nan)
                dest[k][take] = vals
        replications.extend(restore(parent, prior, fold, raw, s, 56 if ue else 1296, number))
        fits.extend(dict(**stat, method=k, **v) for k, v in rep["fit"].items())
        cov.extend(dict(**stat, source=k, **v) for k, v in rep["variance"].items())
        kernels.extend(dict(**stat, method=k, **v) for k, v in rep["kernels"].items())
        for control, panels in rep["equivalence"].items():
            check(set(panels) == ({"ue"} if ue else set(MAIN)), "kernel coverage")
            identity.extend(dict(panel=k, fold=number, control=control, **v)
                            for k, v in panels.items())
    check((allocation == 1).all() and (support >= 0).all()
          and all(np.isfinite(v).all() for m in (quality, scores, effects) for v in m.values()),
          "incomplete cross-fit")
    check(np.allclose(effects["kernel"]+effects["coefficient"], effects["total"],
                      rtol=1e-10, atol=1e-10) and
          np.allclose(effects["down"]+effects["add_low"], effects["total"],
                      rtol=1e-10, atol=1e-10), "factor accounting")
    logs = dict(restored=replications, fits=fits, covariance=cov, kernels=kernels,
                equivalence=identity)
    return scores, quality, effects, support, logs, (rows, query, owners)


def validate_replay(records, keys):
    commands = {(r["key"], r["command"]) for r in records}
    check(len(records) == len(commands) == 432 and
          commands == {(k, i) for k in keys for i in range(2)} and
          all(r["same"] and 0 <= r["error"] <= 2e-6 and
              0 <= r["order_error"] <= 2e-6 for r in records), "head replay")
    return dict(histories=len(keys), commands=len(commands), same=sum(r["same"] for r in records),
                maximum=max(r["error"] for r in records),
                order_max=max(r["order_error"] for r in records))


def synthetic_labels(jobs, inputs, seal_pin, model, projects, audits):
    receipt = verified(inputs, seal_pin, "seal.json")
    check(sha(inputs/"pairs.json") == receipt["pairs"], "paired masks drift")
    pairs = read(inputs/"pairs.json")
    old, _ = archive(jobs, "s54fresh")
    labels, verification = {}, []
    for i, panel in enumerate(MAIN):
        folder = old if i == 0 else inputs/panel
        meta = read(folder/"seal.json")
        if panel in PANELS:
            check(receipt["panels"][panel] == meta, "input seal mismatch")
            project = verified(projects[panel], model["projects"][panel], "project.json")
            audit_root, pin = audits[panel]
            original_head = verified(audit_root, pin, "audit.json")
            check(project["inputs"] == original_head["pin"] == meta["inputs"] and
                  project["capture"] == original_head["original"], "head identity")
            verification.append(dict(panel=panel, **validate_replay(original_head["rows"],
                                                                    project["files"])))
        check(meta["inputs"] == model["inputs"][panel] == sha(folder/"pack/index.json")
              and meta["labels"] == sha(folder/"private.json"), "synthetic reference binding")
    for i, panel in enumerate(MAIN):
        folder = old if i == 0 else inputs/panel
        private = read(folder/"private.json")
        keys = model["entries"][(1+i)*216:(2+i)*216]
        check(keys == sorted(private) == sorted(read(folder/"pack/index.json")["entries"]),
              "synthetic label order")
        labels[panel] = [private[k] for k in keys]
    link = lambda p: {(r["layout"], r["variant"]): r for r in labels[p]}
    a, b = (link(p) for p in PANELS)
    check(len(a) == 216 and a.keys() == b.keys() and all(
        a[k]["rows"] == b[k]["rows"] and a[k]["anchors"] == b[k]["anchors"]
        and a[k]["command"] == b[k]["command"] and a[k]["frames"] != b[k]["frames"] for k in a),
        "paired query/target mismatch")
    return labels, pairs, verification

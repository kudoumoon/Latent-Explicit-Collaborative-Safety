"""E4.54 external readout. Never open the new layouts' test labels."""
from pathlib import Path
import sys

import numpy as np

from experiments.E4_52_history_binding.protocol import check, sha, store
from experiments.E4_53_segment.audit import read
from experiments.E4_53_segment.kernel import fit, kernel, normalized, predict
from experiments.E4_53_segment.labels import reference, role
from experiments.E4_53_segment.reader import fit_indices, training_outcomes
from .inputs import original
from .project import save

PRIMARY = ("action", "b33", "b33_align", "b33_mean", "b33_reverse",
           "frozen_mean", "frozen_reverse", "phase_only")
SECOND = ("vae", "vae_align", "vae_mean", "vae_reverse")
CONTROLS = ("rgb", "rgb_exact", "current", "b33_rgb", "prediction")
METHODS = PRIMARY + SECOND + CONTROLS


def decode_phase(bank, decoder):
    """Hold the stripe and group fixed. Test all four cyclic alignments."""
    p, s, g, b, f, c = bank.shape
    check((g, b, f) == (3, 3, 4) and decoder.shape == (c, 12), "phase geometry")
    # One matrix multiplication for every combination of source window and color phase.
    prod = (bank.reshape(-1, c) @ decoder).reshape(-1, 4, 4, 3)
    pos = np.arange(4)
    align = prod[:, pos, pos].mean(1)
    reverse = prod[:, pos, pos[::-1]].mean(1)
    mean = prod.mean((1, 2))
    shifts = np.stack([prod[:, pos, (pos+i) % 4].mean(1) for i in pos])
    check(np.allclose(shifts.mean(0), mean, atol=1e-12, rtol=1e-11)
          and np.allclose(prod[:, pos[::-1], pos[::-1]].mean(1), align,
                          atol=1e-12, rtol=1e-11), "phase identity failure")
    return {k: y.reshape(p*s, 27) for k, y in
            (("align", align), ("mean", mean), ("reverse", reverse))}


def features(root, pin, panel):
    check((root/"exit").read_text().strip() == "0" and sha(root/"project.json") == pin,
          "unsealed projections")
    meta = read(root/"project.json")
    check(meta["panel"] == panel and len(meta["files"]) == (64 if panel == "ue" else 216)
          and len(meta["fits"]) == {"fresh": 0, "main": 1, "ue": 4}[panel], "projection census")
    return meta, [(root, uid, pins) for uid, pins in sorted(meta["files"].items())]


def batch(entries, control=False):
    suffix = ".controls.npz" if control else ".npz"
    expected = ({"p", "current", "rgb", "rgb_exact"} if control else
                {"action", "support", "b33", "b33_bank", "vae", "vae_bank"})
    values = []
    for root, uid, pins in entries:
        path = root/(uid+suffix)
        check(sha(path) == pins[int(control)], "features changed")
        with np.load(path, allow_pickle=False) as v:
            check(set(v.files) == expected, "feature whitelist")
            values.append(dict(v))
    return values


def scale(x, train):
    check(x.ndim == 2 and x.dtype == np.float64 and np.isfinite(x).all(), "feature type")
    return normalized(x @ x.T, train)


def fit_models(train, y, test, vectors, extra, primary):
    """One fit per representation. Two substitutions reuse the aligned weights."""
    predictions, reports, models = {}, {}, {}
    act = scale(vectors["action"], train)
    b33 = scale(vectors["b33"], train)

    def evaluate(name, gram):
        k = kernel(gram, train)
        alpha, reports[name] = fit(k[train], y)
        models["gram_"+name] = k[train]
        models["alpha_"+name] = alpha
        predictions[name] = predict(k[test], alpha)

    if primary:
        evaluate("action", act)
        evaluate("b33", .5*(act+b33))
        base = .5*act + .25*b33
        aligned = extra["b33_align"]
        norm = scale(aligned, train)
        evaluate("b33_align", base + .25*norm)
        evaluate("phase_only", .5*(act+norm))
        for tag in ("mean", "reverse"):
            other = extra["b33_"+tag]
            evaluate("b33_"+tag, base + .25*scale(other, train))
            # Only held rows change. Keep the training data and alpha fixed.
            switched = aligned.copy()
            switched[test] = other[test]
            mixed = kernel(base + .25*scale(switched, train), train)
            check(np.allclose(mixed[train], models["gram_b33_align"], rtol=0, atol=1e-12),
                  "changed training kernel")
            predictions["frozen_"+tag] = predict(mixed[test], models["alpha_b33_align"])
        return predictions, reports, models

    vae = scale(vectors["vae"], train)
    evaluate("vae", .5*(act+vae))
    for tag in ("align", "mean", "reverse"):
        name = "vae_"+tag
        evaluate(name, .5*act + .25*(vae+scale(extra[name], train)))
    for name in ("rgb", "rgb_exact", "current"):
        evaluate(name, .5*(act+scale(vectors[name], train)))
    evaluate("b33_rgb", .5*act + .25*(b33+scale(vectors["rgb_exact"][:, 9:], train)))
    predictions["prediction"] = vectors["p"][test]
    return predictions, reports, models

def fold_predictions(out, fold, fitted, entries, blobs, train_h, test_h, labels, query, decoder):
    uids = [r[1] for r in entries]
    check(fitted["training"] == sorted(uids[i] for i in train_h)
          and fitted["token_rows"] == len(train_h)*3*30*52, "decoder split changed")
    check(sha(decoder) == fitted["sha"], "decoder drift")
    counts = [len(v["action"]) for v in blobs]
    s = 2 if query else 3
    owners = np.repeat(np.arange(len(counts)), counts)
    obs = np.repeat(owners, s)
    target = training_outcomes(labels, train_h, query)
    train_p = np.flatnonzero(np.isin(owners, train_h))
    train, y = fit_indices(target, train_p, s)
    test = np.flatnonzero(np.isin(obs, test_h))
    check(not np.intersect1d(train_h, test_h).size
          and (len(train_h), len(test_h), len(train), int(y.sum()), len(test)) ==
          ((24, 16, 96, 24, 56) if query else (216, 216, 1152, 240, 1296)),
          "training or testing census")
    n = len(obs)
    state = dict(train=train, y=y, test=test, train_h=train_h, test_h=test_h,
                 owners=owners, uid=np.array(uids, dtype="S24").view(np.uint8).reshape(-1, 24))
    matrices = {k: np.concatenate([v[k] for v in blobs]).reshape(n, -1)
                for k in ("action", "b33", "vae")}
    aux = {}
    with np.load(decoder, allow_pickle=False) as weights:
        for name in ("b33", "vae"):
            bank = np.concatenate([v[name+"_bank"] for v in blobs])
            for tag, value in decode_phase(bank, weights[name]).items():
                aux[name+"_"+tag] = value
            del bank
    # Commit primary predictions before opening the control files for this fold.
    signatures, stats = {}, {}

    def seal(name, payload):
        path = out/(fold+"."+name+".npz")
        signatures[path.name] = save(path, payload)

    seal("rows", state)
    for part in ("primary", "controls"):
        if part == "controls":
            ctrl = batch(entries, control=True)
            matrices.update({k: np.concatenate([v[k] for v in ctrl]).reshape(n, -1)
                             for k in ("rgb", "rgb_exact")})
            matrices["current"] = np.stack([v["current"] for v in ctrl])[obs]
            matrices["p"] = np.concatenate([v["p"] for v in ctrl]).ravel()
            check(matrices["rgb_exact"].shape == (n, 36), "color shape")
        scores, fits, weights = fit_models(train, y, test, matrices, aux, part == "primary")
        check(set(scores) == set(PRIMARY if part == "primary" else SECOND+CONTROLS)
              and all(v.shape == test.shape and ((v >= 0) & (v <= 1)).all()
                      for v in scores.values()), "missing or invalid predictions")
        seal(part, scores)
        seal(part+"_models", weights)
        stats.update(fits)
        print("sealed", fold, part, len(scores), len(test), flush=True)
        del weights
    # Independent targets of the auxiliary decoder. No collision labels here.
    audit = {k: v[test] for k, v in aux.items()}
    audit.update(color=matrices["rgb_exact"][test, 9:], coarse=matrices["rgb"][test, 9:])
    seal("phase", audit)
    return dict(files=signatures, fits=stats, train=int(len(train)), positive=int(y.sum()),
                test=int(len(test)), train_histories=len(train_h), held_histories=len(test_h))


def run(out, panel, archive, source, pin, test_root=None, test_pin=None):
    check(panel in ("main", "ue"), "unknown training panel")
    original(archive, "s53a"+panel)
    meta, entries = features(source, pin, panel)
    index = dict(inputs=meta["inputs"], entries=meta["files"], panel=panel)
    seal = read(archive/"seal.json")
    rows, folds, query = reference(archive/"pack", index, seal)
    if panel == "main":
        fresh, new = features(test_root, test_pin, "fresh")
        check(not set(fresh["files"]).intersection(meta["files"]), "overlapping histories")
        entries += new
        held_inputs = fresh["inputs"]
    else:
        check(test_root is None and test_pin is None, "unexpected UE input")
        held_inputs = meta["inputs"]
    blobs = batch(entries)
    summary = {}
    for fold, fitted in sorted(meta["fits"].items()):
        if panel == "main":
            train_h, test_h = np.arange(216), np.arange(216, 432)
        else:
            tags = np.array([role(r, fold, folds) for r in rows])
            train_h = np.flatnonzero((tags == "train") & [r["family"] == "A" for r in rows])
            test_h = np.flatnonzero(tags == "test")
        summary[fold] = fold_predictions(out, fold, fitted, entries, blobs, train_h, test_h,
                                         rows, query, source/(fold+".decoder.npz"))
    store(out/"models.json", dict(panel=panel, entries=[r[1] for r in entries],
                                  train_project=pin, test_project=test_pin, truth=seal["labels"],
                                  inputs=held_inputs, reports=summary))


if __name__ == "__main__":
    args = sys.argv
    tail = (Path(args[6]), args[7]) if len(args) == 8 else ()
    check(len(args) in (6, 8), "reader arguments")
    run(Path(args[1]), args[2], Path(args[3]), Path(args[4]), args[5], *tail)

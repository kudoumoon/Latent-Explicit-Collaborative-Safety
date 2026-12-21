"""Cross-fitted segment readout. Prediction precedes all test scoring."""
from pathlib import Path
import sys

import numpy as np

from experiments.E4_52_history_binding.protocol import check, sha, store
from .audit import read
from .kernel import fit, kernel, normalized, predict
from .labels import reference, role, ue_targets
from .scene import STATES

VISUAL = ("current", "global_b33", "rgb", "rgb_exact", "vae", "b33")
METHODS = ("action",) + VISUAL
SHIFTS = tuple((i, j) for i, j in np.ndindex(3, 3) if (i, j) != (0, 0))


def data(root, pin):
    check((root/"exit").read_text().strip() == "0" and sha(root/"features.json") == pin,
          "unsealed features")
    index = read(root/"features.json")
    rows = []
    for uid, signature in sorted(index["entries"].items()):
        path = root/(uid+".npz")
        check(sha(path) == signature, "feature changed")
        with np.load(path, allow_pickle=False) as v:
            rows.append(dict(v))
    return index, rows


def gram_matrix(features):
    check(features.ndim == 2 and features.dtype == np.float64
          and np.isfinite(features).all(), "feature type")
    return features @ features.T


def observations(features):
    s = features[0]["action"].shape[1]
    owners = np.repeat(np.arange(len(features)), [len(v["action"]) for v in features])
    obs = np.repeat(owners, s)
    p = len(owners)
    grams = {}
    width = {}
    for name in METHODS:
        if name in ("current", "global_b33"):
            vectors = np.stack([v[name] for v in features])
        else:
            vectors = np.concatenate([v[name] for v in features]).reshape(p*s, -1)
        width[name] = vectors.shape[1]
        grams[name] = gram_matrix(vectors)
    return s, owners, obs, grams, width


def training_outcomes(rows, train_history, query):
    labels = []
    for i in train_history:
        row = rows[i]
        if query:
            check(row["family"] == "A", "no D2 fitting")
            y = ue_targets(row, query)[:, :, 0]
            check((y[:, 0] == 0).all(), "unexpected short event")
            labels.extend(np.where(y[:, 1], 1, 2))
        else:
            labels.extend([r["target"] for r in row["rows"]])
    return np.array(labels)


def fit_indices(targets, train_paths, s):
    check(len(targets) == len(train_paths), "training target coverage")
    at_risk = np.arange(s)[None, :] <= targets[:, None]
    positive = np.arange(s)[None, :] == targets[:, None]
    all_rows = train_paths[:, None]*s + np.arange(s)
    return all_rows[at_risk], positive[at_risk].astype(float)


def views(rows, s):
    """Permute only visual addressing. Do not change command or coefficient order."""
    n = len(rows)
    grid = np.arange(n*2*s).reshape(n, 2, s)
    yield "swap", grid[:, ::-1].ravel()
    by_id = {(r["layout"], r["variant"]): i for i, r in enumerate(rows)}
    table = np.array(list(STATES)).reshape(3, 3)
    for a, b in SHIFTS:
        change = dict(zip(table.flat, np.roll(table, (-a, -b), (0, 1)).flat))
        perm = [by_id[r["layout"], change[r["variant"]]] for r in rows]
        check(all(i != j for i, j in enumerate(perm)) and len(set(perm)) == n, "invalid derangement")
        yield f"other{a}{b}", grid[perm].ravel()


def run_fold(out, fold, rows, reference_folds, query, tables):
    s, owners, obs, grams, _ = tables
    roles = np.array([role(r, fold, reference_folds) for r in rows])
    eligible = np.array([r.get("family", "A") == "A" for r in rows])
    train_h = np.flatnonzero((roles == "train") & eligible)
    train_p = np.flatnonzero(np.isin(owners, train_h))
    target = training_outcomes(rows, train_h, query)
    train, y = fit_indices(target, train_p, s)
    test_h = np.flatnonzero(roles != "train")
    held_p = np.flatnonzero(np.isin(owners, test_h))
    held = np.flatnonzero(np.isin(obs, test_h))
    check(len(train_h) == (24 if query else 144) and len(test_h) == (32 if query else 72)
          and len(held) == len(held_p)*s and not np.intersect1d(train, held).size,
          "disjoint group census")
    states = dict(train=train, roles=roles, held=held, train_h=train_h, test_h=test_h)
    predictions, statuses = {}, {}
    action = normalized(grams["action"], train)
    for name in METHODS:
        if name == "action":
            g = action
        else:
            raw = grams[name]
            if name in ("current", "global_b33"):
                raw = raw[np.ix_(obs, obs)]
            visual = normalized(raw, train)
            g = (action + visual) / 2
        k = kernel(g, train)
        alpha, stats = fit(k[train], y)
        states["alpha_"+name] = alpha
        statuses[name] = stats
        predictions[name] = predict(k[held], alpha)
        if name == "b33" and not query:
            for tag, mapping in views(rows, s):
                # Training references unchanged. Only held-out windows move.
                order = np.arange(len(obs))
                order[held] = mapping[held]
                check(np.array_equal(order[train], train) and set(order[held]) == set(held),
                      "training reference changed")
                changed = (action + visual[np.ix_(order, order)]) / 2
                predictions[tag] = predict(kernel(changed, train)[held], alpha)
    if not query:
        # Separate, position-supervised, physical baseline.
        xy = np.array([rows[i]["centers"] for i in train_h]).reshape(len(train_h), 4)
        k = kernel(normalized(grams["global_b33"], train_h), train_h)
        centre = xy.mean(0)
        alpha = np.linalg.solve(k[train_h] + np.eye(len(train_h)), xy-centre)
        states.update(centre=centre, alpha_xy=alpha)
        predictions["xy"] = (k[test_h] @ alpha + centre).reshape(-1, 2, 2)
    check(all(np.isfinite(p).all() for p in predictions.values()), "invalid prediction")
    files = {}
    for category, contents in (("weights", states), ("held", predictions)):
        name = category + "_" + str(fold) + ".npz"
        with (out/name).open("xb") as stream:
            np.savez(stream, **contents)
        files[name] = sha(out/name)
    return dict(files=files, fits=statuses, n_train=int(len(train)), positive=int(y.sum()),
                n_test=int((roles[obs] == "test").sum()), n_val=int((roles[obs] == "val").sum()))


def main(out, pack, root, pin, truth):
    index, features = data(root, pin)
    seal = read(pack.parent/"seal.json")
    check(seal["labels"] == truth, "incorrect label signature")
    rows, folds, query = reference(pack, index, seal)
    tables = observations(features)
    reports = {}
    for fold in (list(folds) if folds else range(6)):
        reports[str(fold)] = run_fold(out, fold, rows, folds, query, tables)
        print("sealed fold", fold, reports[str(fold)]["n_train"], flush=True)
    store(out/"models.json", dict(features=pin, truth=truth, panel=index["panel"],
                                  width=tables[-1], reports=reports))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4], sys.argv[5])

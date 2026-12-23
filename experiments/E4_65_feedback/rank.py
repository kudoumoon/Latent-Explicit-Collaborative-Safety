"""Frozen order, learned symmetric offset. No V3 inputs at test time."""
import csv
import gzip
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logsumexp

from experiments.E4_64_joint.panel import SHAPE, groups, read, require, save, sha, ROOT

MODES = ("simple", "uniform", "positive", "feedback", "reduced")


def trace(reverse):
    path = ROOT/("E4_63R" if reverse else "E4_63")/"data/terms.csv.gz"
    x = np.full((10584, 6, 5), np.nan)
    with gzip.open(path, "rt") as stream:
        for r in csv.DictReader(stream):
            if r.get("domain", "new") == "new":
                i, j = int(r["case"]), int(r["fold"])
                require(np.isnan(x[i, j, 0]), "duplicate")
                x[i, j] = [float(r[k]) for k in ("AV", "direct", "via", "Context", "plain")]
    require(np.isfinite(x).all(), "terms")
    raw = x.reshape(*SHAPE, 6, 5)
    score = np.log(6.)-logsumexp(-np.logaddexp(0., raw[..., 0]).cumsum(2), axis=-1)
    return np.concatenate([score[..., None], raw[..., 1:].mean(3)], -1)


def design(x, mode):
    values = x[..., :1] if mode == "simple" else x[..., [0, 1, 3, 4]] if mode == "reduced" else x
    avg = (values+values[:, ::-1])/2
    half = (values-values[:, ::-1])/2
    length = np.broadcast_to(np.eye(3), (*x.shape[:3], 3))
    return np.concatenate([length, avg, abs(half), half[..., :1]], -1)


def mass(y, passed, mode):
    w = np.ones_like(y, float)
    if mode in ("positive", "feedback", "reduced"):
        extra = y if mode == "positive" else y & passed
        require(extra.any(), "no feedback")
        w[extra] += y.sum()/extra.sum()
    return w/w.sum()


def train(x, y, passed, mode):
    X = x.reshape(-1, x.shape[-1])
    mu, sd = X.mean(0), X.std(0)
    mu[-1] = 0.
    require(np.all(sd > 1e-12), "constant")
    z = np.column_stack((np.ones(len(X)), (X-mu)/sd))
    t = y.ravel().astype(float)
    omega = mass(y, passed, mode).ravel()

    def objective(w):
        v = z @ w
        penalty = .01*w
        penalty[0] = 0
        return (omega @ (np.logaddexp(0., v)-t*v)+.5*(w @ penalty),
                z.T @ (omega*(expit(v)-t))+penalty)

    result = minimize(objective, np.zeros(z.shape[1]), jac=True, method="L-BFGS-B",
                      bounds=[(None, None)]*(z.shape[1]-1)+[(1.e-6, None)],
                      options=dict(gtol=1e-9, ftol=1e-14, maxiter=500))
    require(result.success and np.isfinite(result.fun), str(result.message))
    return dict(w=result.x.tolist(), mean=mu.tolist(), sd=sd.tolist(), steps=result.nit,
                loss=float(result.fun), extra=int((passed & y).sum()))


def predict(x, params):
    w = np.array(params["w"])
    return w[0]+((x-params["mean"])/params["sd"]) @ w[1:]


def run(out):
    env, layouts, fold, obs, truth = groups()
    passed = np.array([r["decision"] == "PASS" for r in env]).reshape(SHAPE)
    scores = {key: trace(key == "reverse") for key in ("original", "reverse")}
    outputs = {k: dict(stable=v[..., 0]) for k, v in scores.items()}
    params = {}
    for mode in MODES:
        x = {key: design(a, mode) for key, a in scores.items()}
        for key in x:
            outputs[key][mode] = np.full(SHAPE, np.nan)
        for i in range(6):
            take = obs & (fold != i)
            require(take.sum() == 980, "fold")
            model = train(x["original"][take], truth[take] == "PENETRATION", passed[take], mode)
            params[f"{mode}/{i}"] = model
            for key in x:
                outputs[key][mode][fold == i] = predict(x[key][fold == i], model)
        print(mode, flush=True)
    save(out/"weights.json", dict(layouts=layouts, params=params))
    files = ["weights.json"]
    for key, pred in outputs.items():
        delta = lambda a: np.sign(a[:, 0]-a[:, 1])
        for a in pred.values():
            require(np.isfinite(a).all() and np.array_equal(delta(a), delta(pred["stable"])), "order")
        files.append(key+".csv")
        with (out/files[-1]).open("x", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(["case", "layout", *pred])
            for i in range(10584):
                writer.writerow([i, fold[i//6], *(v.flat[i] for v in pred.values())])
    save(out/"done.json", {p: sha(out/p) for p in files})


if __name__ == "__main__":
    run(Path(sys.argv[1]))

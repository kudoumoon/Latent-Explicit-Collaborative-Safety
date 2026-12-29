"""Consume sealed tables. Replay addresses without using their return values for selection."""
import csv
import gzip
import hashlib
import json
from pathlib import Path
import sys
import resource
import time

import numpy as np

from .head import features, fit, predict, choose


ROOT = Path("docs/goal")
N = 1764
SHAPE = (N, 2, 3)
FIELDS = ("AV", "direct", "via", "Context", "plain", "shift", "other")


def sha(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def read(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def save(path, obj):
    with path.open("x") as f:
        json.dump(obj, f, sort_keys=True, allow_nan=False)


def require(ok, why):
    if not ok:
        raise ValueError(why)


def groups():
    env = read(ROOT/"E4_61C/data/environment.csv")
    require(len(env) == N*6, "environment")
    keys = []
    for h, r in enumerate(env[::6]):
        keys.append((r["angle"], r["approach"]))
        for j in range(6):
            row = env[6*h+j]
            require(int(row["history"]) == h and int(row["side"]) == j//3
                    and float(row["length"]) == (.4, .6, .8)[j%3]
                    and all(row[k] == r[k] for k in ("angle", "approach", "view")), "grid")
    names = sorted(set(keys))
    fold = np.array([names.index(k) for k in keys])
    observed = np.array([r["view"] != "missing" for r in env[::6]])
    require(len(names) == 6 and (np.bincount(fold[observed]) == 196).all(), "layout")
    truth = np.array([r["truth"] for r in env]).reshape(SHAPE)
    return env, names, fold, observed, truth


def panel(reverse, env):
    base = ROOT/("E4_63R" if reverse else "E4_62")/"data"
    data = base if reverse else ROOT/"E4_63/data"
    adr = read(base/"addresses.csv")
    rows = read(base/"physical.csv")
    if not reverse:
        rows = [r for r in rows if r["removed"] == "0"]
    require(len(adr) == len(rows) == 6*N, "length")
    for i, (a, r) in enumerate(zip(adr, rows, strict=True)):
        require(a["case"] == r["case"] == str(i) and a["source"] == adr[i//6*6]["source"],
                "history")
        require(int(a["eligible"]) == int(r["eligible" if reverse else "admissible"])
                and (int(a["eligible"]) > 0) == (int(r["rep"]) >= 0), "rep")
        require(r["truth"] == env[i]["truth"] if reverse else r["v3"] == env[i]["decision"], "v3")
    z = np.full((6*N, 6, len(FIELDS)), np.nan)
    with gzip.open(data/"terms.csv.gz", "rt") as stream:
        for r in csv.DictReader(stream):
            if not reverse and r["domain"] != "new":
                continue
            i, f = int(r["case"]), int(r["fold"])
            require(0 <= i < N*6 and 0 <= f < 6 and np.isnan(z[i, f, 0]), "fold duplicate")
            z[i, f] = [float(r[name]) for name in FIELDS]
    require(np.isfinite(z).all(), "incomplete logits")
    refs = {"old_"+k: np.array([float(r["p_"+k]) for r in adr]).reshape(SHAPE)
            for k in ("Context", "AV", "plain")}
    for k, p in refs.items():
        raw = z[:, :, FIELDS.index(k[4:])].reshape(*SHAPE, 6)
        prob = (1-np.exp(-np.logaddexp(0., raw)).cumprod(2)).mean(-1)
        require(np.max(abs(prob-p)) < 1e-8, "reference drift")
    dec = np.array([r["decision" if reverse else "v3"] for r in rows]).reshape(SHAPE)
    delayed = np.array([int(r["delayed"]) for r in rows], bool).reshape(SHAPE)
    rep = np.array([int(r["rep"]) for r in rows]).reshape(SHAPE)
    return dict(x=features(z.mean(1).reshape(*SHAPE, -1)), scores=refs, dec=dec,
                uid=np.array([r["source"] for r in adr[::6]]), delayed=delayed, rep=rep)


def train(panels, fold, obs, truth):
    model = {}
    origin = panels["original"]
    for i in range(6):
        train_ids = obs & (fold != i)
        test = fold == i
        require(train_ids.sum() == 980, "training layout")
        for panel_data in panels.values():
            require(not set(origin["uid"][train_ids]).intersection(panel_data["uid"][test]),
                    "source overlap")
        for name, x in origin["x"].items():
            fitted = fit(x[train_ids], truth[train_ids] == "PENETRATION", name != "no_rank")
            model[f"{i}/{name}"] = fitted
            for panel_data in panels.values():
                if i == 0:
                    panel_data["scores"][name] = np.full(SHAPE, np.nan)
                panel_data["scores"][name][test] = predict(fitted, panel_data["x"][name][test])
        print("fold", i, "complete", flush=True)
    return model


def route(p):
    allowed = p["dec"] == "PASS"
    rep, flag = p["rep"], p["delayed"]
    require(not (flag & (rep < 0)).any(), "no source")
    methods = dict(length=np.broadcast_to(np.arange(3), SHAPE), **p["scores"])
    selected = {}
    for kind in ("read", "prior", "request"):
        ok = allowed & ((~flag) if kind == "request" else (rep >= 0))
        for name, score in methods.items():
            pick = choose(ok, flag if kind == "prior" else np.zeros_like(flag), score)
            selected[kind+"_"+name] = pick
    return selected


def run(out):
    start = time.monotonic()
    for line in Path(__file__).with_name("inputs.sha256").read_text().splitlines():
        digest, file = line.split()
        require(sha(Path(file)) == digest, file)
    env, names, fold, obs, truth = groups()
    panels = {k: panel(k == "reverse", env) for k in ("original", "reverse")}
    require(np.array_equal(panels["original"]["uid"] == panels["reverse"]["uid"], ~obs),
            "negative control")
    model = train(panels, fold, obs, truth)
    save(out/"weights.json", dict(layout=names, models=model))
    for key, p in panels.items():
        picks = route(p)
        with (out/(key+".csv")).open("x", newline="") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(["case", "fold", "decision", "delayed", "address", *p["scores"]])
            for i in range(N*6):
                writer.writerow([i, fold[i//6], p["dec"].flat[i], int(p["delayed"].flat[i]),
                                 p["rep"].flat[i], *(v.flat[i] for v in p["scores"].values())])
        with (out/(key+"_picks.csv")).open("x", newline="") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(["history", *picks])
            for h in range(N):
                writer.writerow([h, *(v[h] for v in picks.values())])
    files = {p.name: sha(p) for p in [out/"weights.json", *sorted(out.glob("*.csv"))]}
    save(out/"locked.json", files)
    print("sealed", sha(out/"locked.json"), "wall", time.monotonic()-start,
          "peak_kib", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, flush=True)


if __name__ == "__main__":
    run(Path(sys.argv[1]))

"""A1/A2. Recompute pre-sigmoid terms, never invert a saturated probability."""
import csv
import gzip
import json
from pathlib import Path
import sys

import numpy as np
from scipy.special import expit, softmax

from .record import C, D, check, finish, pins, read, sha, write

MODES = ("AV", "Context", "plain", "shift", "other")
BASE = Path("outputs/E4_59_recheck/run_20261223_025112_157968")
SOURCE = Path("outputs/E4_61_exchange/run_20261223_043157_284765")
FIT = Path("outputs/E4_61_exchange/run_20261223_050037_629574")


def prefix(z):
    return 1 - np.cumprod(expit(-z), axis=1)


def block(reader, h, window, pair, mode):
    p, (mu, scale, m, s), _ = reader
    a = (h-mu)/scale
    ctx = a @ p["context.weight"].T + p["context.bias"]
    w = p["risk.weight"][0]
    direct = ctx @ w[:ctx.shape[-1]]
    bias = float(p["risk.bias"][0])
    if mode == "Context":
        return direct+bias, None, {}
    raw = pair[int(mode == "shift")]
    if mode == "other":
        raw = raw[np.arange(len(h)) ^ 1]
    x = (np.concatenate([window, raw], axis=-1)-m)/s
    if mode == "plain":
        x[..., 1:] = 0.
    u = np.tanh((x @ p["local.weight"].T + p["local.bias"]) + ctx[:, :, None])
    scores = (u @ p["where.weight"].T + p["where.bias"])[..., 0]
    pool = (u * softmax(scores, axis=2)[..., None]).sum(2)
    via = pool @ w[ctx.shape[-1]:]
    extra = {}
    if mode == "AV":
        extra = dict(direct=direct, via=via, bias=np.full_like(direct, bias),
                     norm_h=np.linalg.norm(a, axis=-1),
                     rms_av=np.sqrt((x[..., 1:]**2).mean(axis=(2, 3))))
    return direct+via+bias, scores, extra


def group_dispersion(x):
    y = x.reshape(7, 7, 2, 3, -1)
    result = []
    for side in range(2):
        for axis in (0, 1):
            v = y[:, :, side].swapaxes(0, axis)
            dev = v-v.mean(0)
            result.append(np.sqrt((dev*dev).mean((0, 3))))
    return np.stack(result).reshape(2, 2, 7, 3)


def measure(data, ids, fold, models, anchor, old):
    h, window, pair = data
    check(all(v.dtype == np.float64 and np.isfinite(v).all() for v in data), "input precision")
    result, addresses, worst = {}, None, 0.
    for k in MODES:
        reader = models["Context" if k == "Context" else "AV", fold]
        z, loc, extra = block(reader, h, window, pair, k)
        result[k] = z
        result.update(extra)
        if k == "AV":
            addresses = loc
        if not old or k in ("AV", "Context"):
            field = k if old else f"fold{fold}_"+k
            ref = np.array([float(anchor[i][field]) for i in ids])
            err = float(abs(prefix(z).ravel()-ref).max())
            check(err < 1.e-8, f"legacy drift {k} {fold} {err}")
            worst = max(err, worst)
    check(all(np.isfinite(v).all() for v in [addresses, *result.values()]), "output")
    return result, addresses, worst


def dump(writer, domain, ids, fold, output):
    writer.writerows((domain, i, fold, *v) for i, v in
                     zip(ids, zip(*(a.ravel() for a in output.values()), strict=True), strict=True))


def old_panel(writer, models):
    from experiments.E4_61C_audit.factor import load
    _, rows, (h, window, pair), (folds, _, _, _) = load(BASE, SOURCE, FIT)
    ref = read(C/"prediction.csv")
    check(len(ref) == len(rows) == 2592, "old coverage")
    for a, b in zip(ref, rows, strict=True):
        check(all(str(a[k]) == str(b[k]) for k in ("uid", "path", "fold", "end_m")), "order")
    worst = 0.
    for fold in range(6):
        idx = np.flatnonzero(folds == fold)
        check(np.all(idx[::2] ^ 1 == idx[1::2]), "old twins")
        ids = (idx[:, None]*3 + np.arange(3)).ravel()
        data = h[idx], window[idx], pair[:, idx]
        output, _, error = measure(data, ids, fold, models, ref, True)
        if not fold:
            writer.writerow(["domain", "case", "fold", *output.keys()])
        dump(writer, "old", ids, fold, output)
        worst = max(worst, error)
    return worst


def locate(loc, mask):
    # Folds x route x segment x tile. Maximize within each fold before averaging.
    current = loc.mean(0).reshape(-1, 300)
    peak = np.maximum.accumulate(loc, axis=2).mean(0).reshape(-1, 300)
    def choose(values):
        return np.where(mask.any(1), np.where(mask, values, -np.inf).argmax(1), -1)
    return choose(current), choose(peak)


def panel(writer, models, jobs, out):
    def source(task):
        p = Path((jobs/task/"run").read_text().strip())
        receipt = D/(task+"_receipt.json")
        check((p/"exit").read_text().strip() == "0" and sha(p/"done.json") == sha(receipt), task)
        return p, json.loads(receipt.read_bytes())

    norm, nr = source("s62norm")
    hy, hr = source("s62hy")
    phys, pr = source("s62phys")
    check(sha(norm/"basis.npz") == nr["basis"], "basis")
    with np.load(norm/"basis.npz") as f:
        center, scale = f["mean"], f["scale"]
    ref = read(D/"addresses.csv")
    env = read(C/"environment.csv")
    index = json.loads((D/"s62prep_receipt.json").read_bytes())["entries"]
    key = {n: k for k, g in index.items() for n in g}
    check(sorted(key) == list(range(1764)) and set(key.values()) == set(hr["records"]), "sources")
    locked, dispersion = [], []
    worst = 0.
    levels = (.32, .4, .52, .6, .72, .8, 1.1)
    for start in range(0, 1764, 49):
        h, w, pair, masks = [], [], [], []
        for i in range(start, start+49):
            uid = key[i]
            js, f = hy/(uid+".json"), hy/(uid+".npz")
            check(sha(js) == hr["records"][uid] and sha(f) == json.loads(js.read_bytes())["file"],
                  "feature")
            with np.load(f) as z:
                h.append(z["b33"])
                w.append(z["window"])
                pair.append(z["pair"].reshape(2, 2, 3, 300, 48))
            file = phys/f"{i}.npz"
            check(sha(file) == pr["files"][str(i)], "physics")
            with np.load(file) as z:
                masks.append(z["mask"])
            for j in range(6):
                a, b = divmod(i-start, 7)
                k = 6*i+j
                r = env[k]
                check((int(r["history"]), int(r["side"]), float(r["first"]), float(r["other"])) ==
                      (i, j//3, levels[(a, b)[j//3]], levels[(b, a)[j//3]]) and
                      ref[k]["source"] == uid and int(ref[k]["case"]) == k, "factorial order")
        raw = np.concatenate(h)
        messages = np.concatenate(pair, axis=1)
        data = (raw-center)/scale, np.concatenate(w), messages
        dh, dm = group_dispersion(raw), group_dispersion(messages[0])
        for side, axis, fixed, step in np.ndindex(2, 2, 7, 3):
            origin = 6*(start+(fixed if axis == 0 else 7*fixed))+side*3+step
            dispersion.append(dict(origin=origin, stride=42 if axis == 0 else 6,
                                   target=int(axis == side), h=dh[side, axis, fixed, step],
                                   pair=dm[side, axis, fixed, step]))
        ids = range(6*start, 6*(start+49))
        raw_scores = []
        for fold in range(6):
            output, loc, error = measure(data, ids, fold, models, ref, False)
            worst = max(worst, error)
            dump(writer, "new", ids, fold, output)
            raw_scores.append(loc)
        current, peak = locate(np.stack(raw_scores), np.concatenate(masks))
        for i, a, b in zip(ids, current, peak, strict=True):
            check(b == int(ref[i]["AV"]), "peak selector")
            locked.append(dict(case=i, current=int(a), peak=int(b)))
        print("verified histories", start+49, flush=True)
    write(out/"locked.csv", locked)
    write(out/"dispersion.csv", dispersion)
    digest = sha(out/"locked.csv")
    print("locked", digest, flush=True)
    original, gaps = read(D/"gaps.csv"), []
    for i in range(1764):
        file = phys/f"{i}.npz"
        check(sha(file) == pr["files"][str(i)], "gap file")
        with np.load(file) as z:
            table = z["gaps"]
        for j in range(6):
            k = 6*i+j
            r = locked[k]
            def gap(field):
                return table[j, r[field]] if r[field] >= 0 else ""
            ref_gap = original[k]["AV_gap"]
            check((ref_gap == "" and r["peak"] < 0) or
                  (r["peak"] >= 0 and abs(float(ref_gap)-gap("peak")) < 1.e-10), "gap")
            gaps.append(dict(case=k, current=gap("current"), peak=gap("peak")))
    check(sha(out/"locked.csv") == digest, "lock")
    write(out/"verified.csv", gaps)
    return worst


def main(out, jobs):
    from experiments.E4_62_conflict.transfer import readers
    pins()
    models = readers(FIT)
    with gzip.open(out/"terms.csv.gz", "xt", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        old = old_panel(writer, models)
        print("old", old, flush=True)
        new = panel(writer, models, jobs, out)
    finish(out, old=old, new=new)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))

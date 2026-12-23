"""Score frozen six folds and seal every address before opening depth arrays."""
import csv
import gzip
import json
from pathlib import Path
import sys

import numpy as np

from experiments.E4_62_conflict.capture import PROJ, inputs
from experiments.E4_62_conflict.score import predict, seal, select, NORM, LOCATORS
from experiments.E4_62_conflict.transfer import readers
from experiments.E4_63_transfer.readout import block, prefix, MODES, FIT
from experiments.E4_63_transfer.record import check, sha, pins, read, D, write
from experiments.E4_59_recheck.physical import verify
from experiments.E4_52_history_binding.protocol import store
from .physics import PREP


def run(jobs, name):
    return Path((jobs/name/"run").read_text().strip())


def evaluate(out, jobs, old, hy_pin, phys_pin):
    pins()
    prep, hy, phys = [run(jobs, k) for k in ("s63rp", "s63rhy", "s63rph")]
    norm = run(old, "s62norm")
    index = inputs(prep, PREP)
    meta = seal(hy, hy_pin)
    control = seal(phys, phys_pin)
    basis = seal(norm, NORM)
    check(index["direction"] == "reverse" and meta["projection"] == PROJ and
          meta["parent"] == control["parent"] == PREP and meta["seed"] == 453 and
          index["entries"].keys() == meta["records"].keys(), "binding")
    check(sha(norm/"basis.npz") == basis["basis"] and len(control["files"]) == 1764,
          "normalization")
    with np.load(norm/"basis.npz") as z:
        mean, scale = z["mean"], z["scale"]
    models = readers(FIT)
    locked = {}
    worst = 0.
    previous = read(D/"addresses.csv")
    old_h = {r["input"]: r for r in map(json.loads, (D/"hy_records.jsonl").read_bytes().splitlines())}
    identical = 0
    with gzip.open(out/"terms.csv.gz", "xt", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["case", "fold", *MODES, "direct", "via", "bias", "norm_h", "rms_av"])
        for n, (uid, group) in enumerate(index["entries"].items()):
            path, data = hy/(uid+".json"), hy/(uid+".npz")
            check(sha(path) == meta["records"][uid], "metadata")
            record = json.loads(path.read_bytes())
            check(record["input"] == uid and record["selected"] == [0, 1, 2, 3] and
                  sha(data) == record["file"], "features")
            if uid in old_h:
                check(record["hidden"] == old_h[uid]["hidden"] and
                      record["vae"] == old_h[uid]["vae"], "unchanged control drift")
                identical += len(group)
            with np.load(data) as z:
                b, pair, window = z["b33"], z["pair"], z["window"]
                support = z["support"].sum((0, 3)).reshape(6)
            probs, loc = predict(models, mean, scale, b, pair, window)
            h = (b-mean)/scale
            message = pair.reshape(2, 2, 3, 300, 48)
            terms = []
            for f in range(6):
                scores = []
                for k in MODES:
                    model = models["Context" if k == "Context" else "AV", f]
                    logits, _, cols = block(model, h, window, message, k)
                    if k == "AV":
                        extra = cols
                    err = float(np.max(abs(prefix(logits).ravel()-probs[k][f])))
                    check(err < 1.e-8, "probability")
                    worst = max(worst, err)
                    scores.append(logits)
                terms.append(np.stack(scores+list(extra.values()), axis=-1).reshape(6, 10))
            check(np.isfinite(terms).all(), "terms")
            for i in group:
                file = phys/f"{i}.npz"
                check(sha(file) == control["files"][str(i)], "physics")
                with np.load(file) as z:
                    masks = z["mask"]
                for j in range(6):
                    case = i*6+j
                    row = dict(case=case, source=uid, support=int(support[j]), eligible=int(masks[j].sum()))
                    for k in MODES:
                        row["p_"+k] = float(probs[k][:, j].mean())
                        if uid in old_h:
                            check(previous[case]["source"] == uid and
                                  abs(row["p_"+k]-float(previous[case]["p_"+k])) < 1e-8, "negative control")
                    for f in range(6):
                        writer.writerow([case, f, *terms[f][j]])
                    locked[case] = dict(**row, **select({k: a[j] for k, a in loc.items()}, masks[j]))
            if (n+1) % 98 == 0:
                print("selected", n+1, flush=True)
    check(identical == 588 and sorted(locked) == list(range(10584)), "exact coverage")
    write(out/"addresses.csv", [locked[i] for i in range(10584)])
    addr = sha(out/"addresses.csv")
    print("locked", addr, flush=True)
    selected = read(out/"addresses.csv")
    records = []
    for i in range(1764):
        file = phys/f"{i}.npz"
        check(sha(file) == control["files"][str(i)], "physics")
        with np.load(file) as z:
            axes, depth, pose, gaps, masks = (z[k] for k in ("axes", "depth", "pose", "gaps", "mask"))
        for j in range(6):
            case = 6*i+j
            row = selected[case]
            path = np.array([[0., 0., 1.], [*(axes[j//3]*(.4, .6, .8)[j%3]), 1.]])
            result = dict(case=case)
            for k in LOCATORS:
                for name in (k, "free_"+k):
                    tile = int(row[name])
                    if name == k:
                        check((tile == -1 and not masks[j].any()) or
                              (tile >= 0 and masks[j, tile]), "mask")
                    v = None if tile == -1 else verify(depth, pose, path, tile)
                    check(v is None or abs(v-gaps[j, tile]) < 1.e-10, "physical read")
                    result[name+"_gap"] = v
            records.append(result)
    write(out/"gaps.csv", records)
    check(sha(out/"addresses.csv") == addr, "lock")
    store(out/"done.json", dict(input=PREP, model=basis["model"], norm=NORM, hy=hy_pin,
                                physics=phys_pin, unchanged=identical, error=worst,
                                files={k: sha(out/k) for k in ("terms.csv.gz", "addresses.csv", "gaps.csv")}))


if __name__ == "__main__":
    evaluate(*map(Path, sys.argv[1:4]), *sys.argv[4:])

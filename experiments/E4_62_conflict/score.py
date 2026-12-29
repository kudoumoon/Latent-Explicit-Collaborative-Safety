"""Frozen transfer. Lock all addresses before reading any physical verification array."""
import csv
import json
from pathlib import Path

import numpy as np

from experiments.E4_52_history_binding.protocol import check, sha, store
from experiments.E4_59_recheck.physical import verify
from experiments.E4_59_recheck.train import write
from experiments.E4_61C_audit.factor import FITS
from .capture import inputs, PROJ
from .transfer import apply, readers, VARIANTS

PREP = "4c9cfd6a42cab2609cce179e0158c3cef6a52ffdd2e24a17a134a1d4365c10bb"
PHYS = "abef8d7095738436eab28d61e3839f5cc7a2bf78eec0f066259084d63c9a63ab"
NORM = "b6ee5580502b14631cd85ab6a26546435b6251362d76fb92acad90145b898bdf"
LOCATORS = ("AV", "shift", "other", "plain", "trajectory")


def seal(folder, digest):
    check((folder/"exit").read_text().strip() == "0" and sha(folder/"done.json") == digest,
          "receipt")
    return json.loads((folder/"done.json").read_bytes())


def predict(models, mean, scale, b33, pair, window):
    h = (b33-mean)/scale
    check(h.shape == (2, 3, 24576) and pair.shape == (2, 6, 300, 48)
          and window.shape == (2, 3, 300, 1), "shapes")
    pair = pair.reshape(2, 2, 3, 300, 48)
    probs, locations = {}, {}
    for mode in VARIANTS:
        fold = [apply(models["Context" if mode == "Context" else "AV", i],
                      mode, h, window, pair) for i in range(6)]
        probs[mode] = np.stack([p for p, _ in fold]).reshape(6, 6)
        if mode != "Context":
            locations[mode] = np.stack([a for _, a in fold]).mean(0).reshape(6, 300)
    locations["trajectory"] = window[..., 0].cumsum(axis=1).reshape(6, 300)
    check(all(np.isfinite(x).all() for x in (*probs.values(), *locations.values())), "finite")
    return probs, locations


def select(loc, allowed):
    check(allowed.shape == (300,) and allowed.dtype == bool and set(loc) == set(LOCATORS),
          "locator interface")
    picked = {}
    for k, v in loc.items():
        check(v.shape == (300,) and np.isfinite(v).all(), "invalid scores")
        picked[k] = int(np.where(allowed, v, -np.inf).argmax()) if allowed.any() else -1
        picked["free_"+k] = int(v.argmax())
    return picked


def score(out, jobs, pin):
    def run(name):
        return Path((jobs/name/"run").read_text().strip())

    prep, hy, norm, physics = map(run, ("s62prep", "s62hy", "s62norm", "s62phys"))
    receipt = seal(hy, pin)
    index = inputs(prep, PREP)
    check(receipt["projection"] == PROJ and receipt["parent"] == PREP
          and index["entries"].keys() == receipt["records"].keys()
          and len(receipt["records"]) == 1182, "capture coverage")
    phys = seal(physics, PHYS)
    basis = seal(norm, NORM)
    check(sha(norm/"basis.npz") == basis["basis"] and basis["model"] == FITS
          and max(basis["errors"].values()) < 1.e-8 and basis["test0"] < 1.e-10, "transform")
    with np.load(norm/"basis.npz") as z:
        mean, scale = z["mean"], z["scale"]
    models = readers(Path("outputs/E4_61_exchange/run_20261223_050037_629574"))
    locked = {}
    for n, (uid, group) in enumerate(index["entries"].items()):
        desc = hy/(uid+".json")
        data = hy/(uid+".npz")
        check(sha(desc) == receipt["records"][uid], "sample record")
        meta = json.loads(desc.read_bytes())
        check(meta["input"] == uid and meta["selected"] == [0, 1, 2, 3] and
              sha(data) == meta["file"], "binding")
        with np.load(data) as z:
            p, loc = predict(models, mean, scale, z["b33"], z["pair"], z["window"])
            support = z["support"].sum((0, 3)).reshape(-1)
        for i in group:
            file = physics/f"{i}.npz"
            check(sha(file) == phys["files"][str(i)], "physics")
            with np.load(file) as z:
                masks = z["mask"]
            for j in range(6):
                row = dict(case=6*i+j, source=uid, segment_support=int(support[j]),
                           eligible=int(masks[j].sum()))
                for k, a in p.items():
                    row["p_"+k] = a[:, j].mean()
                    for f in range(6):
                        row[f"fold{f}_"+k] = a[f, j]
                locked[6*i+j] = dict(**row, **select({k: a[j] for k, a in loc.items()}, masks[j]))
        if (n+1) % 100 == 0:
            print("selected", n+1, flush=True)
    check(sorted(locked) == list(range(10584)), "all rows")
    predictions = [locked[i] for i in range(10584)]
    write(out/"addresses.csv", predictions)
    address_pin = sha(out/"addresses.csv")
    print("locked", address_pin, flush=True)
    keys = [prefix+k for prefix in ("", "free_") for k in LOCATORS]
    cases = []
    with (out/"addresses.csv").open() as f:
        reader = csv.DictReader(f)
        for i in range(1764):
            file = physics/f"{i}.npz"
            check(sha(file) == phys["files"][str(i)], "physical integrity")
            with np.load(file) as z:
                axes, depth, pose, gaps, masks = (z[k] for k in ("axes", "depth", "pose", "gaps", "mask"))
            for j in range(6):
                row = next(reader)
                path = np.array([[0., 0., 1.], [*(axes[j//3]*(.4, .6, .8)[j%3]), 1.]])
                check(int(row["case"]) == 6*i+j, "row")
                score_row = dict(case=6*i+j)
                for k in keys:
                    tile = int(row[k])
                    if not k.startswith("free_"):
                        check((tile == -1 and not masks[j].any()) or
                              (tile >= 0 and masks[j, tile]), "availability")
                    gap = None if tile == -1 else verify(depth, pose, path, tile)
                    check(gap is None or abs(gap-gaps[j, tile]) < 1.e-10, "retrieval mismatch")
                    score_row[k+"_gap"] = gap
                cases.append(score_row)
    check(sha(out/"addresses.csv") == address_pin, "read-only")
    write(out/"gaps.csv", cases)
    store(out/"done.json", dict(model=FITS, preparation=PREP, capture=pin, basis=NORM,
                                physics=PHYS, files={"addresses.csv": address_pin,
                                                     "gaps.csv": sha(out/"gaps.csv")}))

"""Fixed six-fold readouts of archived trajectory-conditioned messages."""
import csv
import json
from pathlib import Path
import sys

import numpy as np
from scipy.special import expit

from experiments.E4_52_history_binding.protocol import sha, check, store
from experiments.E4_53_segment.kernel import normalized, kernel, fit, hazards
from experiments.E4_53_segment.scene import LENGTHS, make_layout, truth
from .gram import sequence

PIN = "b4ffc9ad8947397a7c659614d7664bf97daa3b0a8f4759513f995b38a0533b1c"
MODELS = ("P", "Q", "W", "avg", "wrong", "B", "BP", "BQ", "Bwrong")
INTERVENTIONS = ("BPswap", "BPmean", "Pswap")


def design():
    rows = []
    for panel, layout, state, _ in sequence():
        labels = truth(make_layout(layout), state)
        for k, path in enumerate("UV"):
            event = labels[k]["target"]
            for j, end in enumerate(LENGTHS):
                rows.append(dict(panel=panel, layout=layout, state=state, path=path, end_m=end,
                                 fold=(layout-455101) % 6, at_risk=int(event >= j),
                                 onset=int(event == j), block=int(event <= j)))
    return rows


def routes(n):
    return np.arange(n).reshape(-1, 2, 3)[:, ::-1].reshape(-1)


def path_controls(p, swap):
    wrong = p[np.ix_(swap, swap)]
    avg = .25*(p+wrong+p[swap, :]+p[:, swap])
    return wrong, avg


def intervene(b, p, tr, test, source):
    """Kernel for held rows with only P switched, or centered P set to zero."""
    ix = np.ix_(test, tr)
    dots = b[ix].copy()
    norm = b.diagonal()[test].copy()
    if source is not None:
        dots += p[np.ix_(source, tr)]
        norm += p.diagonal()[source]
    dots *= .5
    d2 = .5*(norm[:, None]+(b.diagonal()+p.diagonal())[tr])-2*dots
    check(d2.min() >= -1.e-8, "joint intervention metric")
    return 1+.5*(dots+np.exp(-.5*np.maximum(d2, 0.)))


def learn(out, raw, rows):
    swap = routes(len(rows))
    raw["wrong"], raw["avg"] = path_controls(raw["P"], swap)
    folds, eligible, labels = [np.array([r[k] for r in rows]) for k in ("fold", "at_risk", "onset")]
    result = {m: np.full(len(rows), np.nan) for m in MODELS+INTERVENTIONS}
    fits, saved = [], {}
    for fold in range(6):
        tr = np.flatnonzero((folds != fold) & (eligible == 1))
        te = np.flatnonzero(folds == fold)
        check(len(tr) == 1920 and len(te) == 432 and labels[tr].sum() == 400
              and np.array_equal(np.sort(swap[te]), te), "fold membership")
        saved[f"train_{fold}"] = tr
        normalized_inputs = {name: normalized(x, tr) for name, x in raw.items()}
        b, p = normalized_inputs["B"], normalized_inputs["P"]
        for m in MODELS:
            mat = (normalized_inputs[m] if m in normalized_inputs else
                   .5*(b+normalized_inputs[m[1:]]))
            k = kernel(mat, tr)
            alpha, record = fit(k[tr], labels[tr])
            saved[f"{m}_{fold}"] = alpha
            result[m][te] = k[te] @ alpha
            if m == "BP":
                check(np.max(abs(intervene(b, p, tr, te, te)-k[te])) < 1.e-9, "joint kernel")
                result["BPswap"][te] = intervene(b, p, tr, te, swap[te]) @ alpha
                result["BPmean"][te] = intervene(b, p, tr, te, None) @ alpha
            if m == "P":
                result["Pswap"][te] = k[swap[te]] @ alpha
            fits.append(dict(model=m, fold=fold, **record))
        print("fold", fold, "fitted", len(fits), flush=True)
    check(len(fits) == 54 and all(np.isfinite(v).all() for v in result.values()), "fit census")
    with (out/"coefficients.npz").open("xb") as stream:
        np.savez(stream, **saved)
    store(out/"fits.json", fits)
    for name, logit in result.items():
        risk = hazards(expit(logit).reshape(-1, 3))[0].ravel()
        for i, r in enumerate(rows):
            r[name+"_logit"] = logit[i]
            r[name] = risk[i]


def references(rows):
    for path, name, column in [("E4_57/data/endpoints.csv", "old", "original"),
                               ("E4_55/data/scores.csv", "npw", "prediction")]:
        file = Path("docs/goal")/path
        pin = ("00296c406d8bb1f4d116e09d4c78353e36d6e598f7eaa7f4f6fd64394648796f" if name == "old"
               else "d22c114805f988c6c4e050e2cc378bc1122cb8edc8d679d8fa0c1e429a5b782d")
        check(sha(file) == pin, "historical reference "+name)
        def ident(r):
            return r["panel"], int(r["layout"]), r["state"], r["path"], float(r["end_m"])
        with file.open(newline="") as f:
            lookup = {ident(r): r for r in csv.DictReader(f) if r["panel"] in ("warp", "uniform")}
        for r in rows:
            ref = lookup.pop(ident(r))
            check(int(ref["block"]) == r["block"], "target mismatch")
            x = float(ref[column])
            check(0 <= x <= 1, "reference risk")
            r[name] = x if name == "old" else 1.-x
            if name == "npw":
                r["npw_alarm"] = int(x < .8)
        check(not lookup, "extra references")


def main(out, base):
    check((base/"exit").read_text().strip() == "0" and sha(base/"gram.json") == PIN,
          "gram receipt")
    check(sha(base/"raw.npz") == json.loads((base/"gram.json").read_text())["sha"], "gram hash")
    with np.load(base/"raw.npz", allow_pickle=False) as f:
        raw = dict(f)
    rows = design()
    learn(out, raw, rows)
    references(rows)
    with (out/"predictions.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    store(out/"done.json", dict(pin=PIN, files={s: sha(out/s) for s in
                              ("predictions.csv", "fits.json", "coefficients.npz")}))


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))

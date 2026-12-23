"""Recompute development counts using the sealed predictions and write log."""
import csv
import gzip
from collections import Counter, defaultdict
from pathlib import Path
import json

import numpy as np

from experiments.E4_64_joint.panel import ROOT, SHAPE, groups, read, require, sha
from experiments.E4_64_joint.measure import score, n

DATA = Path(__file__).parent/"data"


def inputs():
    for line in Path("experiments/E4_65_feedback/inputs.sha256").read_text().splitlines():
        pin, name = line.split()
        require(sha(Path(name)) == pin, name)
    for name, pin in json.loads((DATA/"a.json").read_bytes()).items():
        require(sha(DATA/name) == pin, name)
    env, layouts, fold, observed, truth = groups()
    y = truth == "PENETRATION"
    thin = np.array([float(r["radius"]) == .008 for r in env]).reshape(SHAPE)
    near = np.array([round((float(r["length"])-float(r["first"]))*100) == 8
                     for r in env]).reshape(SHAPE)
    reports, labels = {}, {}
    for flip, key in enumerate(("original", "reverse")):
        old = read(ROOT/"E4_64/data"/(key+".csv"))
        new = read(DATA/(key+".csv"))
        for i, (a, b) in enumerate(zip(old, new, strict=True)):
            require(str(i) == a["case"] == b["case"] and int(b["layout"]) == fold[i//6], "case")

        def column(rows, name):
            return np.array([float(r[name]) for r in rows]).reshape(SHAPE)

        passed = np.array([r["decision"] == "PASS" for r in old]).reshape(SHAPE)
        stable = column(new, "stable")
        require(abs(-np.expm1(-stable)-column(old, "old_AV")).max() < 1e-8, "survival")
        raw = {m: column(new, m) for m in list(new[0])[3:]}
        probs = {m: np.exp(-np.logaddexp(0., -a)) for m, a in raw.items()}
        probs.update({m: column(old, m) for m in ("old_AV", "joint")})
        output = {}
        labels[flip] = (y, passed, probs)
        for m, p in probs.items():
            alarm = p >= .5
            order = raw.get(m, stable if m == "old_AV" else p)
            d = order[:, 0]-order[:, 1]
            if m in raw:
                require(np.array_equal(np.sign(d), np.sign(stable[:, 0]-stable[:, 1])), "order")
            splits = {"observed": observed, "missing": ~observed,
                      "total": np.ones_like(observed), "turn": np.array(
                          [r["view"] == "turn" for r in env[::6]]),
                      "occlusion": np.array([r["view"] == "occlusion" for r in env[::6]])}
            splits.update({"/".join(t): observed & (fold == j) for j, t in enumerate(layouts)})
            output[m] = {}
            for group, ids in splits.items():
                take = ids[:, None, None]
                case = score(p[ids], truth[ids])
                one = (y[:, 0] != y[:, 1]) & ids[:, None]
                contact8 = ((truth == "CONTACT").any(1) & near.any(1) & one)
                wins = d*np.where(y[:, 0], 1, -1) > 0
                case.update(rank=n(one & wins), both_miss=n(take & y & passed & ~alarm),
                            contact8_rank=n(contact8 & wins), contact8=n(contact8),
                            contact8_correct=n(contact8 & (alarm == y).all(1)))
                for label, mask in (("thin", thin & y), ("thin_8", thin & near),
                                    ("thin_contact", thin & (truth == "CONTACT")), ("penetration8", near)):
                    case[label] = [n(take & mask & (alarm != y)), n(take & mask)]
                output[m][group] = case
        reports[key] = output
    return reports, labels


def writes(labels):
    path = DATA/"writes.csv.gz"
    receipt = json.loads((DATA/"c.json").read_bytes())
    require(sha(path) == receipt[path.name] and all(sha(DATA/(s+".json")) == receipt[s]
            for s in ("a", "b")), "sealed")
    totals, seen = defaultdict(Counter), {}
    static = {}
    with gzip.open(path, "rt") as f:
        for r in csv.DictReader(f):
            flip, h, rem, same, passed, cover = [int(r[k]) for k in
                ("flip", "history", "removed", "same", "pass_mask", "support")]
            pool, when, method = (r[k] for k in ("pool", "when", "method"))
            key = (flip, h, rem, pool, when)
            if method == "geometry":
                require(key not in seen, "group")
                seen[key] = [same, cover, r["index"], 0]
            ref = seen[key]
            ref[3] += 1
            require(cover & ~passed == 0 and (same or method == "geometry"), "route")
            if not rem:
                static[(flip, h, pool, when, method)] = cover
                y, allowed, probs = labels[flip]
                require(sum(1 << i for i in np.flatnonzero(allowed[h])) == passed, "pass")
                error = sum(1 << i for i in np.flatnonzero(y[h] & allowed[h]))
                require(cover & ~error == 0, "spurious historical witness")
            for subset in (["static"] if not rem else ["removed", "same" if same else "changed"]):
                c = totals[f"{flip}/{subset}/{pool}/{when}/{method}"]
                c["n"] += 1
                c["writes"] += int(int(r["index"]) >= 0)
                c["eligible"] += int(r["choices"])
                c["incomparable"] += int(r["incomparable"])
                c["ceiling"] += int(r["max_cover"])
                c["changed"] += int(ref[2] != r["index"])
                c["different_support"] += int(ref[1] != cover)
                c["same_depth"] += int(r["same_depth"])
                c["support"] += cover.bit_count()
                c["histories"] += int(cover != 0)
                c["from_"+r["source"]] += cover.bit_count()
                if rem:
                    c["also_static"] += (static[(flip, h, pool, when, method)] & cover).bit_count()
                else:
                    c["novel7"] += sum(int(bool(cover & (1 << j))) for j in range(6)
                                       if flip and h*6+j in range(9284, 9321, 6))
                    for m in ("joint", "positive", "feedback"):
                        miss = sum(1 << j for j in np.flatnonzero(probs[m][h] < .5))
                        c["uncovered_"+m] += (error & miss & ~cover).bit_count()
    require(len(seen) == 58800 and all(v[3] == (5 if v[0] else 1) for v in seen.values()), "counts")
    return totals


if __name__ == "__main__":
    a, b = inputs()
    print(json.dumps(dict(heads=a, memory=writes(b)), indent=2, sort_keys=True, allow_nan=False))

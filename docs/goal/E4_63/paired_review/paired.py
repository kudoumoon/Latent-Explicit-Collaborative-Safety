"""Post-hoc recount of frozen E4.63 tables. Run from the project root."""
from collections import defaultdict
import csv
from decimal import Decimal, localcontext
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

root = Path("docs/goal")
models = ("AV", "Context", "plain", "shift", "other", "direct", "via")


def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def load():
    for step in ("E4_61C", "E4_62", "E4_63"):
        folder = root/step/"data"
        for line in (folder/"SHA256SUMS").read_text().splitlines():
            digest, file = line.split()
            assert hashlib.sha256((folder/file).read_bytes()).hexdigest() == digest
    env = rows(root/"E4_61C/data/environment.csv")
    addresses = rows(root/"E4_62/data/addresses.csv")
    assert len(env) == len(addresses) == 10584
    by_key = defaultdict(dict)
    for i, r in enumerate(env):
        assert int(addresses[i]["case"]) == i
        if r["view"] == "missing":
            continue
        delta = round(100*(float(r["length"])-float(r["first"])))
        if delta not in (0, 8):
            continue
        assert r["truth"] == ("CONTACT" if delta == 0 else "PENETRATION")
        keys = tuple(r[k] for k in ("angle", "approach", "view", "radius", "length", "other"))
        sub = (int(r["side"]), delta)
        assert sub not in by_key[keys]
        by_key[keys][sub] = i
    assert len(by_key) == 504 and all(len(g) == 4 for g in by_key.values())
    values = {m: np.full((len(env), 6), np.nan) for m in models}
    with gzip.open(root/"E4_63/data/terms.csv.gz", "rt") as f:
        for r in csv.DictReader(f):
            if r["domain"] == "new":
                i, j = int(r["case"]), int(r["fold"])
                assert np.isnan(values["AV"][i, j])
                for k in models:
                    values[k][i, j] = float(r[k])
    assert all(np.isfinite(v).all() for v in values.values())
    return by_key, values, addresses


def describe(v):
    return dict(n=len(v), wins=int((v > 0).sum()), tied=int((v == 0).sum()),
                losses=int((v < 0).sum()), mean=float(v.mean()), median=float(np.median(v)))


def probability(x):
    # Use exact input doubles and deterministic decimal arithmetic for this secondary comparison.
    # Alarm counts still refer to the frozen FP64 outputs.
    with localcontext() as ctx:
        ctx.prec = 60
        return [sum(1 / (1 + (-Decimal.from_float(float(z))).exp()) for z in row) / 6
                for row in x]


def recount():
    table, values, addresses = load()
    ix = np.array([[r[(s, d)] for s in (0, 1) for d in (0, 8)] for r in table.values()])
    assert ix.shape == (504, 4)
    report = {}
    for model, v in values.items():
        c0, p0, c1, p1 = v[ix.T]
        local = np.concatenate((p0-c0, p1-c1))
        avg = local.mean(1)
        stats = dict(local=describe(avg), side0=describe((p0-c0).mean(1)),
                     side1=describe((p1-c1).mean(1)),
                     penetration1_vs_contact0=describe((p1-c0).mean(1)),
                     penetration0_vs_contact1=describe((p0-c1).mean(1)),
                     contact_shift=describe((c0-c1).mean(1)),
                     penetration_shift=describe((p0-p1).mean(1)),
                     all_folds_positive=int((local > 0).all(1).sum()),
                     fold_wins=(local > 0).sum(0).tolist())
        if model in models[:5]:
            c, p = v[ix[:, ::2].T.reshape(-1)], v[ix[:, 1::2].T.reshape(-1)]
            prob = lambda z: np.exp(-np.logaddexp(0., -z)).mean(1)
            precise = [float(a-b) for a, b in zip(probability(p), probability(c), strict=True)]
            stats["segment_probability_decimal60"] = describe(np.array(precise))
            stats["correct_at_half"] = int(((prob(c) < .5) & (prob(p) >= .5)).sum())
            stats["cumulative_at_half"] = int(sum(
                float(addresses[i]["p_"+model]) < .5 <= float(addresses[j]["p_"+model])
                for i, j in ix.reshape(-1, 2)))
            stats["both_above99"] = int(((prob(c) >= .99) & (prob(p) >= .99)).sum())
            stats["loss_pairs"] = np.concatenate((ix[:, :2], ix[:, 2:]))[avg <= 0].tolist()
            stats["both_directions_ordered"] = int(((avg[:504] > 0) & (avg[504:] > 0)).sum())
            stats["within_quartet_separable"] = int((np.minimum(p0.mean(1), p1.mean(1)) >
                                                      np.maximum(c0.mean(1), c1.mean(1))).sum())
        if model in ("AV","Context","plain","shift","other"):
            bounds = {}
            for s in (0, 1):
                for length in (0, 1, 2):
                    contact = ix[:, 2*s]
                    contact = contact[contact%3 == length]
                    penetr = ix[:, 2*s+1]
                    penetr = penetr[penetr%3 == length]
                    assert len(contact) == len(penetr) == 168
                    z = v.mean(1)
                    a, b = int(contact[z[contact].argmax()]), int(penetr[z[penetr].argmin()])
                    bounds[f"{s}/{length}"] = dict(high_contact=a, low_penetration=b,
                                                   contact_z=float(z[a]), penetration_z=float(z[b]))
            stats["bounds"] = bounds
            lo = (c0-p1).mean(1)
            hi = (p0-c1).mean(1)
            both = (p0.mean(1) > c0.mean(1)) & (p1.mean(1) > c1.mean(1))
            l = int(np.argmax(np.where(both, lo, -np.inf)))
            h = int(np.argmin(np.where(both, hi, np.inf)))
            stats["constant_side_offset"] = dict(lower=float(lo[l]), upper=float(hi[h]),
                                                  lower_ids=ix[l].tolist(), upper_ids=ix[h].tolist())
        report[model] = stats
    return report


if __name__ == "__main__":
    print(json.dumps(recount(), indent=2, allow_nan=False))

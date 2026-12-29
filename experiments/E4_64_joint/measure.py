"""Only evaluate after both orientations have locked predictions and addresses."""
from pathlib import Path
import sys
import json
import numpy as np
from .panel import read, save, sha, groups, ROOT, SHAPE, require


def n(x):
    return int(np.count_nonzero(x))


def score(p, truth):
    y = truth == "PENETRATION"
    alarm = p >= .5
    discord = y[:, 0] != y[:, 1]
    gap = (p[:, 0]-p[:, 1])*np.where(y[:, 0], 1, -1)
    both = (alarm == y).all(1)
    result = dict(brier=float(np.mean((p-y)**2)), danger=n(y), missed=n(y & ~alarm),
                  free=n(truth == "FREE"), contact=n(truth == "CONTACT"),
                  false_free=n(alarm & (truth == "FREE")), false_contact=n(alarm & (truth == "CONTACT")),
                  down=n(np.diff(p, axis=2) < 0), revoke=n(alarm[:, :, :-1] & ~alarm[:, :, 1:]))
    for name, mask in (("all", discord), ("d0", discord & y[:, 0]), ("d1", discord & y[:, 1]),
                       ("contact_pair", discord & (truth == "CONTACT").any(1))):
        result[name] = dict(total=n(mask), win=n(mask & (gap > 0)), tie=n(mask & (gap == 0)),
                            correct=n(mask & both))
    for name, mask in (("both_safe", ~y.any(1)), ("both_danger", y.all(1))):
        result[name] = [n(mask & both), n(mask)]
    for i in range(2):
        result["side"+str(i)] = dict(miss=n(y[:, i] & ~alarm[:, i]),
                                     false=n(~y[:, i] & alarm[:, i]))
    return result


def review(dec, flag, addr, picks, gap, truth, raw):
    allow = dec == "PASS"
    err = allow & (truth == "PENETRATION")
    proven = allow & (gap < -.001)
    require(not (proven & ~err).any() and not ((addr < 0) & proven).any(), "spurious")
    stats = {}
    for kind in ("prior", "read", "request"):
        request = kind == "request"
        pool = allow & (~flag if request else (addr >= 0))
        active = pool.any((1, 2))
        top = pool.copy()
        if kind == "prior":
            top &= flag | ~(flag & pool).any((1, 2), keepdims=True)
        outcomes = err if request else proven
        stats[kind] = dict(histories=n(active), multiple=n(top.sum((1, 2)) > 1),
                           cross=n(top.any(2).all(1)), ceiling=n((pool & outcomes).any((1, 2))),
                           top_ceiling=n((top & outcomes).any((1, 2))))
        for key, pick in picks.items():
            if not key.startswith(kind+"_"):
                continue
            idx = (np.flatnonzero(active), pick[active]//3, pick[active]%3)
            require(np.array_equal(active, pick >= 0) and np.all(pick < 6)
                    and top[idx].all(), "request scope")
            hits = outcomes[idx]
            stats[kind][key[len(kind)+1:]] = dict(
                hit=n(hits), changed=n(pick != picks[kind+"_length"]),
                normal=n(truth[idx] != "PENETRATION"), contact=n(truth[idx] == "CONTACT"),
                danger=n(err[idx]), never=n(err[idx] & (raw[idx] == -1)))
    stats["v3"] = dict(total=n(err), histories=n(err.any((1, 2))), normal_pass=n(allow & ~err),
                       unknown=n(dec == "UNKNOWN"), delayed=n(allow & flag), delayed_err=n(err & flag),
                       never=n(err & (raw == -1)), available=n(proven))
    return stats


def compute(out):
    files = json.loads((out/"locked.json").read_bytes())
    require(len(files) == 5 and all(sha(out/k) == v for k, v in files.items()), "prediction lock")
    env, names, fold, obs, truth = groups()
    report = {}
    for key in ("original", "reverse"):
        rev = key == "reverse"
        rows = read(out/(key+".csv"))
        picks = read(out/(key+"_picks.csv"))
        require([int(r["case"]) for r in rows] == list(range(10584))
                and [int(r["history"]) for r in picks] == list(range(1764)), "keys")
        phys = read(ROOT/("E4_63R" if rev else "E4_62")/"data/physical.csv")
        if not rev:
            phys = [r for r in phys if r["removed"] == "0"]
        for i, (r, a) in enumerate(zip(rows, phys, strict=True)):
            require(int(r["fold"]) == fold[i//6] and a["case"] == str(i)
                    and r["decision"] == a["decision" if rev else "v3"]
                    and r["address"] == a["rep"] and r["delayed"] == a["delayed"], "address")
        gap = np.array([float(a["rep_gap"]) if a["rep_gap"] else np.nan for a in phys]).reshape(SHAPE)
        addr = np.array([int(r["address"]) for r in rows]).reshape(SHAPE)
        require(np.array_equal(addr >= 0, np.isfinite(gap)), "return")
        dec = np.array([r["decision"] for r in rows]).reshape(SHAPE)
        flag = np.array([int(r["delayed"]) for r in rows], bool).reshape(SHAPE)
        raw = np.array([int(a["raw"]) if rev else -2 for a in phys]).reshape(SHAPE)
        plans = {k: np.array([int(r[k]) for r in picks]) for k in list(picks[0])[1:]}
        metrics = {}
        for name in list(rows[0])[5:]:
            p = np.array([float(r[name]) for r in rows]).reshape(SHAPE)
            require(((p >= 0) & (p <= 1)).all(), "probability")
            splits = {"observed": obs, "missing": ~obs, "all": np.ones_like(obs)}
            splits.update({"/".join(label): obs & (fold == i) for i, label in enumerate(names)})
            metrics[name] = {group: score(p[idx], truth[idx]) for group, idx in splits.items()}
            require(metrics[name]["observed"]["all"]["total"] == 1344, "discordant pairs")
        report[key] = dict(metrics=metrics, review=review(dec, flag, addr, plans, gap, truth, raw))
    return report


if __name__ == "__main__":
    path = Path(sys.argv[1])
    save(path/"summary.json", compute(path))
    save(path/"done.json", {k: sha(path/k) for k in ("locked.json", "summary.json")})

"""Exploratory breakdown after the predeclared contact / 8 cm comparison."""
import json
import numpy as np
from docs.goal.E4_65.metrics import DATA, read, groups, ROOT, SHAPE, n


def compute():
    env, _, _, obs, truth = groups()
    radius = np.array([r["radius"] for r in env], float).reshape(SHAPE)
    near = np.array([round(100*(float(r["length"])-float(r["first"]))) == 8
                     for r in env]).reshape(SHAPE)
    cases = np.arange(len(env)).reshape(SHAPE)
    views = np.array([r["view"] for r in env]).reshape(SHAPE)
    y = truth == "PENETRATION"
    pair = near.any(1) & (truth == "CONTACT").any(1) & obs[:, None]
    result = {}
    for k in ("original", "reverse"):
        a = read(DATA/(k+".csv"))
        b = read(ROOT/"E4_64/data"/(k+".csv"))
        old = np.array([float(r["stable"]) for r in a]).reshape(SHAPE)
        joint = np.array([float(r["joint"]) for r in b]).reshape(SHAPE)
        flags = {m: np.array([float(r[m]) for r in a]).reshape(SHAPE) >= 0
                 for m in ("positive", "feedback")}
        passed = np.array([r["decision"] == "PASS" for r in b]).reshape(SHAPE)
        a0, a1 = flags["positive"], flags["feedback"]
        out = dict(fixed=cases[passed & y & ~a0 & a1].tolist(),
                   new=cases[passed & y & a0 & ~a1].tolist(),
                   never_alerts={m: v.ravel()[9284:9321:6].tolist() for m, v in flags.items()})
        if k == "original":
            del out["never_alerts"]
        for size, rad in (("thin", .008), ("thick", .04)):
            ids = near & (radius == rad) & pair[:, None]
            win = old > old[:, ::-1]
            c = lambda mask: dict(total=n(mask), stable=n(mask & win),
                                  joint=n(mask & (joint > joint[:, ::-1])),
                                  **{m: n(mask & (v == y).all(1, keepdims=True)) for m, v in flags.items()})
            out[size] = dict(all=c(ids), turn=c(ids & (views == "turn")),
                             occlusion=c(ids & (views == "occlusion")),
                             sides=[c(ids[:, j:j+1] & (np.arange(2)[None, :, None] == j)) for j in (0, 1)],
                             lengths=[c(ids & (cases%3 == j)) for j in range(3)],
                             wrong=cases[ids & ~win].tolist())
        result[k] = out
    return result


if __name__ == "__main__":
    print(json.dumps(compute(), sort_keys=True, indent=2))

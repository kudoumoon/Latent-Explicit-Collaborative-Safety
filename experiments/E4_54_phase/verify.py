"""Pre-score engineering checks against every archived E4.53 local vector."""
from pathlib import Path
import sys

import numpy as np
from scipy.linalg import solve

from experiments.E4_52_history_binding.protocol import check, sha, store
from experiments.E4_53_segment.audit import read
from .inputs import original
from .reader import features


def verify(old, new, pin, panel):
    old_pin = original(old, "s53d"+panel)
    index = read(old/"features.json")
    current, entries = features(new, pin, panel)
    check(current["capture"] == index["capture"] and current["inputs"] == index["inputs"]
          and current["files"].keys() == index["entries"].keys(), "projection join")
    worst = {k: 0. for k in ("b33", "vae", "rgb", "current", "rgb_exact", "action", "p", "support")}
    for root, key, hashes in entries:
        src = old/(key+".npz")
        check(sha(src) == index["entries"][key], "old projection")
        with np.load(src, allow_pickle=False) as before:
            for suffix, expected in zip((".npz", ".controls.npz"), hashes, strict=True):
                src = root/(key+suffix)
                check(sha(src) == expected, "new projection")
                with np.load(src, allow_pickle=False) as values:
                    for k in worst.keys() & set(values):
                        prior, now = before[k], values[k]
                        check(prior.shape == now.shape and prior.dtype == now.dtype, "shape or type")
                        err = float(np.max(abs(now-prior)))
                        check(err < 1e-11 if k in ("b33", "vae") else err == 0., "projection drift")
                        worst[k] = max(worst[k], err)
    solvers = []
    for fold, fit in current["fits"].items():
        path = new/(fold+".decoder.npz")
        check(sha(path) == fit["sha"], "normal equations")
        with np.load(path, allow_pickle=False) as v:
            for k in ("b33", "vae"):
                xx, xy = v[k+"_xx"], v[k+"_xy"]
                ridge = .01*xx.diagonal().mean()
                independent = solve(xx+np.eye(len(xx))*ridge, xy, assume_a="pos")
                error = float(abs(v[k]-independent).max())
                check(error < 1e-10, "independent CPU solve")
                solvers.append(dict(fold=fold, feature=k, max_abs=error))
    print(panel, len(entries), worst, max(s["max_abs"] for s in solvers), flush=True)
    return dict(entries=len(entries), predecessor=old_pin, projection=pin, errors=worst, solves=solvers)


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    results = {}
    for i, name in zip((2, 5), ("main", "ue"), strict=True):
        results[name] = verify(Path(sys.argv[i]), Path(sys.argv[i+1]), sys.argv[i+2], name)
    store(folder/"verification.json", results)

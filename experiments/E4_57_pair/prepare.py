"""Rebuild the fixed predictors and compute independent endpoint derivatives."""
from pathlib import Path
import sys

import numpy as np

from experiments.E4_52_history_binding.protocol import sha, store, check
from experiments.E4_56_flow.gradients import frozen, join
from experiments.E4_56_flow.manifest import decoder


def main(out, older, jobs):
    ids, fields, _, gram = frozen(older, jobs)
    _, audit, logit, risk = join(jobs, ids, fields)
    print("prior scores", audit, flush=True)
    contents = dict(decoder=decoder(older), ids=np.asarray(ids), logits=logit[1], risk=risk[1])
    for j, field in enumerate(fields):
        for k in ("train", "test", "scale", "dist", "derivative", "factor", "weight"):
            contents[f"{k}{j}"] = getattr(field, k)
        grad = []
        for start in range(0, len(field.test), 96):
            ix = np.arange(start, start + 96)
            grad.append(field.integral(ix, ix, 2))
        contents[f"g{j}"] = np.vstack(grad)
        check(np.isfinite(contents[f"g{j}"]).all(), "gradient")
    path = out/"fields.npz"
    with path.open("xb") as f:
        np.savez(f, **contents)
    store(out/"ready.json", dict(gram=gram, audit=audit, sha=sha(path), n=len(ids)))


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))

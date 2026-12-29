"""Post-hoc analysis of numerical ties and coincident errors. No threshold tuning."""
import gzip
import csv
from pathlib import Path
import json

import numpy as np
from experiments.E4_64_joint.measure import compute
from experiments.E4_64_joint.panel import read, sha, ROOT, SHAPE, groups, require


def audit(out):
    receipt = json.loads((out/"done.json").read_bytes())
    require(sha(out/"done.json") == read(out.parent/"runs.csv")[0]["evidence_sha256"], "receipt")
    require(all(sha(out/k) == v for k, v in receipt.items()), "output hashes")
    require(compute(out) == json.loads((out/"summary.json").read_bytes()), "recount")
    _, _, _, obs, truth = groups()
    y = truth == "PENETRATION"
    o = np.broadcast_to(obs[:, None, None], SHAPE)
    discord = (y[:, 0] != y[:, 1]) & obs[:, None]
    report = {}
    for key, stage in (("original", "E4_63"), ("reverse", "E4_63R")):
        z = np.full((6*len(obs), 6), np.nan)
        with gzip.open(ROOT/stage/"data/terms.csv.gz", "rt") as f:
            for row in csv.DictReader(f):
                if row.get("domain", "new") == "new":
                    z[int(row["case"]), int(row["fold"])] = float(row["AV"])
        log_survival = -np.logaddexp(0., z.reshape(*SHAPE, 6)).cumsum(2)
        score = np.log(6.)-np.logaddexp.reduce(log_survival, axis=-1)
        data = read(out/(key+".csv"))

        def column(name, dtype=float):
            return np.array([r[name] for r in data], dtype=dtype).reshape(SHAPE)

        require(abs(-np.expm1(-score)-column("old_AV")).max() < 1e-8, "old score")
        gap = (score[:, 0]-score[:, 1])*np.where(y[:, 0], 1, -1)
        decision = column("decision", str)
        flag = column("delayed", int) == 1
        err = (decision == "PASS") & y
        recovered = discord & ((column("old_AV") >= .5) != y).any(1)
        good = ((column("joint") >= .5) == y).all(1)
        results = dict(log_wins=int((discord & (gap > 0)).sum()),
                       log_ties=int((discord & (gap == 0)).sum()),
                       gained=int((recovered & good).sum()),
                       lost=int((discord & ~recovered & ~good).sum()))
        for method in list(data[0])[5:]:
            p = column(method)
            miss = (p < .5) & y & o
            results[method] = dict(
                rejected=int((miss & (decision == "REJECT")).sum()),
                passed=int((miss & err).sum()), flagged=int((miss & err & flag).sum()),
                unflagged=[int(i) for i in np.flatnonzero(miss & err & ~flag)],
                normal_requests=int(((p >= .5) & ~y & (decision == "PASS") & ~flag).sum()))
        report[key] = results
    return report


if __name__ == "__main__":
    print(json.dumps(audit(Path(__file__).parent/"data"), indent=2, sort_keys=True))

"""Keep raw hashes exact. Report Brier rounding separately from discrete changes."""
import json
import math
from docs.goal.E4_65.metrics import DATA, inputs, writes, require, read, sha
from docs.goal.E4_65.boundary import compute


def compare(expected, actual, diffs, key=""):
    if isinstance(expected, dict):
        require(expected.keys() == actual.keys(), key)
        for name, value in expected.items():
            compare(value, actual[name], diffs, name)
    elif expected != actual:
        require(key == "brier" and math.isfinite(actual), key)
        diffs.append(abs(expected-actual))


def verify():
    for line in (DATA/"SHA256SUMS").read_text().splitlines():
        digest, file = line.split()
        require(sha(DATA/file) == digest, file)
    for row in read(DATA.parent/"runs.csv"):
        if row["exit"] == "0":
            name = {"s65a": "a", "s65b2": "b", "s65c": "c"}[row["task"]]
            require(sha(DATA/(name+".json")) == row["evidence_sha256"], name)
    diffs = []
    heads, labels = inputs()
    compare(json.loads((DATA/"results.json").read_bytes()), dict(heads=heads, memory=writes(labels)), diffs)
    require(json.dumps(compute(), sort_keys=True, indent=2)+"\n" == (DATA/"boundary.json").read_text(),
            "boundary")
    print("Discrete results match. Brier differences", len(diffs), "max", max(diffs, default=0.))
    require(all(x <= 1e-14 for x in diffs), "Brier drift")


if __name__ == "__main__":
    verify()

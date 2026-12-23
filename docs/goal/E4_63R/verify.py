"""Verify the released CPU and HY summaries against the frozen case tables."""
import json
import math
from compare import compute
from components import analyze
from physical_recount import ROOT, DATA, main, read, sha


def compare(actual, expected):
    if isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for key in expected:
            compare(actual[key], expected[key])
    elif isinstance(expected, float):
        assert math.isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-12)
    else:
        assert actual == expected


def verify():
    assert __debug__
    for line in (DATA/"SHA256SUMS").read_text().splitlines():
        digest, file = line.split()
        assert digest == sha(DATA/file)
    for row in read(ROOT/"runs.csv"):
        if row["exit"] == "0":
            name = {"s63rhy2": "s63rhy", "s63re2": "s63re"}.get(row["task"], row["task"])
            assert sha(DATA/(name+"_receipt.json")) == row["evidence_sha256"]
    compare(main(), json.loads((DATA/"physical_summary.json").read_bytes()))
    compare(compute(), json.loads((DATA/"summary.json").read_bytes()))
    compare(analyze(), json.loads((DATA/"components.json").read_bytes()))
    print("E4.63-R physical and HY summaries verified")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions must be enabled")
    verify()

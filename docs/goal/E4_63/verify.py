"""Check the run ledger, public tables and regenerated diagnostics."""
import hashlib
import json
import math
import subprocess
import sys

from recount import ROOT, DATA, read


def compare(a, b):
    if isinstance(a, dict):
        assert a.keys() == b.keys()
        for k in a:
            compare(a[k], b[k])
    elif isinstance(a, float):
        assert math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-12), (a, b)
    else:
        assert a == b, (a, b)


if __name__ == "__main__":
    if not __debug__:
        raise ValueError("Do not disable assertions")
    lines = (DATA/"SHA256SUMS").read_text().splitlines()
    pins = {s.split()[1]: s.split()[0] for s in lines}
    assert len(pins) == len(lines)
    assert set(pins) == {p.name for p in DATA.iterdir() if p.name != "SHA256SUMS"}
    for file, pin in pins.items():
        assert hashlib.sha256((DATA/file).read_bytes()).hexdigest() == pin
    jobs = read(ROOT/"runs.csv")
    assert len(jobs) == 2 and {r["task"] for r in jobs} == {"s63a", "s63b"}
    for r in jobs:
        assert r["commit"] == "6297028a66510ebfd3003ea76147d9a31c75e24f"
        assert r["exit"] == "0" and pins[r["task"]+"_receipt.json"] == r["evidence_sha256"]
    actual = json.loads(subprocess.check_output([sys.executable, "-B", str(ROOT/"recount.py")]))
    compare(actual, json.loads((DATA/"summary.json").read_text()))
    print("Verified E4.63 A1/A2/B1, both receipts and all public summaries")

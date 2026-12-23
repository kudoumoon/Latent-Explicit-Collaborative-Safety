"""Cross-check run receipts, public derivatives and all recorded statistics."""
import hashlib
import json
import math

from recount import ROOT, DATA, OLD, read, environment, attrition, overlap, risks, interventions


def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def equal(x, y):
    if isinstance(x, dict):
        assert x.keys() == y.keys()
        for k in x:
            equal(x[k], y[k])
    elif isinstance(x, list):
        for a, b in zip(x, y, strict=True):
            equal(a, b)
    elif isinstance(x, float):
        assert math.isclose(x, y, rel_tol=0., abs_tol=1e-12)
    else:
        assert x == y


def main():
    for folder in (OLD, DATA):
        for line in (folder/"SHA256SUMS").read_text().splitlines():
            pin, name = line.split("  ")
            assert digest(folder/name) == pin
    runs = read(ROOT/"runs.csv")
    assert len(runs) == len(set(r["task"] for r in runs)) == 6
    assert [r["task"] for r in runs if r["exit"] != "0"] == ["s61cue"]
    for r in runs:
        if r["exit"] == "0":
            f = DATA/(r["task"]+"_receipt.json")
            assert digest(f) == r["evidence_sha256"]
            for name, pin in json.loads(f.read_text()).get("files", {}).items():
                if name not in ("weights.pt", "risk.npz", "location.npz", "histories.jsonl"):
                    assert digest(DATA/name) == pin
    fit = DATA/"s61cfactor_receipt.json"
    replay = json.loads((DATA/"s61creplay_receipt.json").read_text())
    assert replay["parent"] == digest(fit)
    assert len(replay["errors"]) == 90 and max(replay["errors"].values()) < 1e-8
    assert json.loads(fit.read_text())["errors"] == [0., 0., 0.]
    u = json.loads((DATA/"s61cue2_receipt.json").read_text())
    for k, total in u["totals"].items():
        assert sum(r[k] for r in u["families"].values()) == total
    assert sum(u["maps"].values()) == u["totals"]["histories"] == 200
    orig = read(OLD/"cases.csv")
    result = dict(environment=environment(), attrition=attrition(), overlap=overlap(orig),
                  risks=risks(orig, read(DATA/"prediction.csv")),
                  interventions=interventions(orig, read(DATA/"swap.csv")))
    equal(json.loads(json.dumps(result, allow_nan=False)), json.loads((DATA/"summary.json").read_text()))
    print("Verified E4.61-C public tables, trace, receipts, UE totals and paired summaries.")


if __name__ == "__main__":
    main()

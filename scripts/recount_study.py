"""Check a small falsifiable set of published claims against their source tables."""
from collections import Counter
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def rows(path):
    with (ROOT / path).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def require(actual, expected):
    if actual != expected:
        raise ValueError(f"{actual!r} differs from the frozen count {expected!r}")


def recount():
    a = rows("outputs/E1_7_verification/run_20261213_122213_686999/results.csv")
    bad = "PENETRATION"
    require((len(a), sum(r["reference"] == bad for r in a),
             sum(r["reference"] == bad != r["sweep"] for r in a),
             sum(r["reference"] != bad == r["sweep"] for r in a)), (36, 20, 3, 2))
    b = rows("outputs/E2_15_directed/run_20261216_175600_247659/results.csv")
    one = [r for r in b if r["arm"] == "one" and r["truth"] == bad]
    require((len(one), sum(r["decision"] == "PASS" for r in one),
             sum(r["ref_decision"] == "PASS" for r in one)), (72, 8, 8))
    print("E1.07 Sweep misses 3/20 and false blocks 2/16. E2.15 one and reference misses 8/72 each.")

    base = "docs/goal/E4_68E/e68live1."
    pred = rows(base + "predictions.csv")
    rev = rows(base + "reviews.csv")

    def subset(data, mode):
        group = [r for r in data if r["mode"] == mode]
        by = {tuple(r[k] for k in ("scene", "history", "side", "prefix")): r for r in group}
        require((len(group), len(by)), (567, 567))
        return by

    small, full, near = subset(pred, "near32"), subset(pred, "all416"), subset(rev, "near32")
    for other in (full, near):
        require({k: r["carry"] for k, r in small.items()},
                {k: r["carry"] for k, r in other.items()})
    require({int(r["cost"]) for r in small.values()}, {32})
    require({int(r["cost"]) for r in full.values()}, {416})
    counts = Counter((r["truth"], r["carry"]) for r in near.values())
    require(counts, {(bad, "REJECT"): 145, ("FREE", "PASS"): 74, (bad, "UNKNOWN"): 132,
                     ("FREE", "UNKNOWN"): 156, ("CONTACT", "UNKNOWN"): 60})
    refuted = [r for r in near.values() if int(r["refuted"]) > 0]
    require((len(refuted), sum(r["truth"] == bad for r in refuted)), (107, 33))
    print("E4.68-E carry agrees on 567/567, 348 unknown, 33/107 dangerous despite local refutation.")

    models = json.loads((ROOT / "docs/goal/E4_68G/results/g68score1.json").read_bytes())["methods"]
    for name, target in [("early", (175, 41, 67, .14957)), ("depth", (176, 30, 79, .14822))]:
        record = models[name]["all"]
        risk, site = record["risk"], record["local"]["full"]["active"]
        require(tuple(risk[k] for k in ("n", "block", "free", "contact", "false_contact")),
                (1326, 345, 977, 4, 4))
        require((site["n"], record["swap"]["n"]), (78, 90))
        require((risk["missed"], site["hit4"], record["swap"]["win"],
                 round(risk["brier"], 5)), target)
        print(f"E4.68-G {name} missed {risk['missed']}/345, active hit {site['hit4']}/78,"
              f" swap {record['swap']['win']}/90, Brier {risk['brier']:.5f}.")
    early = models["early"]["all"]["risk"]
    require((early["missed_missing"], early["missing"]), (147, 238))


if __name__ == "__main__":
    recount()

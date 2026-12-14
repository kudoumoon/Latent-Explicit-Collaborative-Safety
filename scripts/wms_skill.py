"""Offline WMS skill preflight. Never starts an experiment or grants approval."""

import argparse
import csv
import hashlib
import io
import json
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
TABLE = "outputs/E1_7_verification/run_20261213_122213_686999/results.csv"
NAMES = (
    "wms-research-orchestrator", "icml-experiment-reviewer",
    "scientific-integrity-audit", "gpu-experiment-manager",
    "experiment-reproducibility", "research-memory",
)


def read_local(relative):
    path = ROOT / relative
    if path.resolve() != path or not path.is_file():
        raise ValueError(f"Missing or redirected evidence: {relative}")
    return path.read_bytes()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def recount(data):
    rows = list(csv.DictReader(io.StringIO(data.decode("utf-8"))))
    labels = {"PENETRATION", "CONTACT", "FREE"}
    seen = set()
    pairs = Counter()
    for row in rows:
        case = row["case"]
        ref, pred = row["reference"], row["sweep"]
        if not case or case in seen or {ref, pred} - labels or row["stable"] != "True":
            raise ValueError(f"Invalid, duplicate or unstable case: {case}")
        seen.add(case)
        pairs[ref, pred] += 1
    if not seen:
        raise ValueError("No cases")
    hazard = "PENETRATION"
    safe = sorted(labels - {hazard})
    positive = sum(pairs[hazard, x] for x in labels)
    return {
        "n": len(seen),
        "miss": [sum(pairs[hazard, x] for x in safe), positive],
        "false_reject": [sum(pairs[x, hazard] for x in safe), len(seen) - positive],
        "confusion": {x: {y: pairs[x, y] for y in sorted(labels)} for x in sorted(labels)},
    }


def preflight(name):
    files = [f".agents/skills/{name}/SKILL.md", "AGENTS.md", "docs/RESEARCH_PLAN.md"]
    report = {"skill": name, "authorized_by_helper": False,
              "sha256": {path: digest(read_local(path)) for path in files}}
    if name in {"icml-experiment-reviewer", "scientific-integrity-audit",
                "experiment-reproducibility"}:
        raw = read_local(TABLE)
        expected = f"{digest(raw)}  {TABLE}"
        if read_local("docs/results.sha256").decode().splitlines().count(expected) != 1:
            raise ValueError("E1.7 results digest absent, duplicated or changed")
        report["sha256"][TABLE] = digest(raw)
        report["archived_E1_7_only"] = recount(raw)
    elif name == "gpu-experiment-manager":
        report.update(launch=False, device_probe=False, mode="plan-only")
    elif name == "research-memory":
        report["evidence_index"] = {
            path: digest(read_local(path)) for path in ["docs/experiments.md", "docs/results.sha256"]
        }
    else:
        report["local_skills"] = [key for key in NAMES if key != name
                                  and (ROOT / ".agents/skills" / key / "SKILL.md").is_file()]
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("skill", choices=NAMES)
    print(json.dumps(preflight(parser.parse_args().skill), indent=2))

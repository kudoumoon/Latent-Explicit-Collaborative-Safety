"""Read-only E2.10-D admission check using independently trusted pins."""

import argparse
import importlib.util
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT = "experiments/E2_10_action"
EXPERIMENT_ID = "E2.10-D"
DESIGN_REVIEW = "design_review/v1.json"
CLAIMS = {"ADAPT"}
CONFIG = f"code/{EXPERIMENT}/config.json"
SOURCES = {
    CONFIG,
    f"code/{EXPERIMENT}/run.py",
    f"code/{EXPERIMENT}/contrast.py",
    f"code/{EXPERIMENT}/design.md",
    "code/src/wms/spatial.py",
    "code/experiments/E2_08_memory/scenes.py",
    "code/experiments/E2_08_memory/evaluate.py",
    "code/experiments/E2_08_memory/metrics.py",
}


def check(run, pins_path, claim=None, root=ROOT):
    # Keep the profile and additional checks local to this invocation.
    spec = importlib.util.spec_from_file_location("e19_gate", Path(__file__).with_name("e19_gate.py"))
    gate = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gate)
    # current_matched in checks.json certifies identical inputs across arms.
    gate.PROFILES[EXPERIMENT_ID] = (EXPERIMENT, DESIGN_REVIEW, "run.py", CLAIMS, (97920, 192, 5832))
    check_files = gate.check_files

    def verify_files(run, files, pinned, commit, root, profile):
        gate.require(profile == gate.PROFILES[EXPERIMENT_ID], "Wrong experiment")
        # Reuse the exact documents authenticated by the Git and digest checks.
        docs = check_files(run, files, pinned, commit, root, profile)
        gate.require(SOURCES <= files.keys(), "Missing E2.10-D code snapshot")
        gate.require({"events.csv", "visits.csv"} <= files.keys(), "Missing E2.10-D tables")
        design = docs[DESIGN_REVIEW]
        gate.require(design["experiment_id"] == EXPERIMENT_ID, "Design experiment mismatch")
        gate.require(design["config_hash"] == files["config.json"] == files[CONFIG],
                     "E2.10-D config mismatch")
        gate.require(design.get("required_revisions", []) == []
                     and docs[gate.REVIEW]["required_revisions"] == [], "Unresolved revisions")
        return docs

    gate.check_files = verify_files
    return gate.check(run, pins_path, claim, root)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("pins", type=Path)
    parser.add_argument("--claim", choices=sorted(CLAIMS))
    args = parser.parse_args()
    try:
        result = check(args.run, args.pins, args.claim)
    except (ValueError, KeyError, OSError, TypeError, OverflowError, subprocess.CalledProcessError) as exc:
        result = {"status": "HOLD", "evidence": "HOLD", "reason": str(exc)}
    print(json.dumps(result, sort_keys=True))
    return 0 if result["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())

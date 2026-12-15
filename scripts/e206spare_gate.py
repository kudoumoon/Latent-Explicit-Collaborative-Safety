"""Read-only E2.06-R2 admission check using independently trusted pins."""

import argparse
import importlib.util
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT = "experiments/E2_06_spare"
EXPERIMENT_ID = "E2.06-R2"
DESIGN_REVIEW = "design_review/v1.json"
CLAIMS = {"SPARE"}
CONFIG = f"code/{EXPERIMENT}/config.json"
SOURCES = {
    CONFIG,
    "code/experiments/E2_05_route/route_g.py",
    f"code/{EXPERIMENT}/stress.py",
    "code/experiments/E2_06_range/field.py",
    "code/experiments/E2_06_range/spare.py",
    "code/experiments/E2_06_range/representative.py",
    "code/experiments/E2_06_range/config.json",
    "code/experiments/E2_05_keep/revisit.py",
    "code/experiments/E2_05_keep/stream.py",
    "code/experiments/E2_05_keep/archive.py",
    "code/experiments/E2_05_keep/keep.py",
    "code/experiments/E2_05_write/door.py",
    "code/experiments/E2_05_write/score.py",
    "code/src/wms/evidence.py",
}


def check(run, pins_path, claim=None, root=ROOT):
    # Load an isolated copy so SPARE cannot change the accepted profiles of other gates.
    spec = importlib.util.spec_from_file_location("e19_gate", Path(__file__).with_name("e19_gate.py"))
    gate = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gate)
    gate.PROFILES[EXPERIMENT_ID] = (EXPERIMENT, DESIGN_REVIEW, "run.py", CLAIMS, (23400, 600, 9600))

    run = Path(run).resolve()
    raw = (run / gate.MANIFEST).read_bytes()
    manifest = gate.parse(raw)
    gate.require(manifest["experiment_id"] == EXPERIMENT_ID, "Wrong experiment")
    result = gate.check(run, pins_path, claim, root)
    gate.require(gate.sha(raw) == result["snapshot_hash"], "Snapshot changed")

    # The shared checker already verifies run.py and every archived source against Git.
    files = manifest["files"]
    gate.require(SOURCES <= files.keys(), "Missing SPARE code snapshot")
    data = (run / DESIGN_REVIEW).read_bytes()
    gate.require(gate.sha(data) == files[DESIGN_REVIEW], "Design review changed")
    design = gate.parse(data)
    gate.require(design["experiment_id"] == EXPERIMENT_ID, "Design experiment mismatch")
    gate.require(design["config_hash"] == files["config.json"] == files[CONFIG],
                 "SPARE config mismatch")
    return result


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

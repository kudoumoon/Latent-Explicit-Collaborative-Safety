"""Read-only E2.05-W1 admission check using independently trusted pins."""

import argparse
import importlib.util
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT = "experiments/E2_05_write"
EXPERIMENT_ID = "E2.05-W1"
VERSIONS = ("v1", "v2")


def check(run, pins_path, claim=None, root=ROOT, version="v1"):
    # Keep the W1 profile local to this call, including when both gates are imported.
    spec = importlib.util.spec_from_file_location("e19_gate", Path(__file__).with_name("e19_gate.py"))
    gate = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gate)
    gate.require(version in VERSIONS, "Unknown design review version")
    review = f"design_review/{version}.json"
    gate.PROFILES[EXPERIMENT_ID] = (EXPERIMENT, review, "door.py", {"W1"}, (24960, 240, 3840))

    run = Path(run).resolve()
    raw = (run / gate.MANIFEST).read_bytes()
    manifest = gate.parse(raw)
    gate.require(manifest["experiment_id"] == EXPERIMENT_ID, "Wrong experiment")
    result = gate.check(run, pins_path, claim, root)
    gate.require(gate.sha(raw) == result["snapshot_hash"], "Snapshot changed")

    files = manifest["files"]
    config = f"code/{EXPERIMENT}/config.json"
    sources = {config, f"code/{EXPERIMENT}/run.py", f"code/{EXPERIMENT}/door.py",
               "code/src/wms/evidence.py"}
    gate.require(sources <= files.keys(), "Missing W1 code snapshot")
    data = (run / review).read_bytes()
    gate.require(gate.sha(data) == files[review], "Design review changed")
    design = gate.parse(data)
    gate.require(design["experiment_id"] == EXPERIMENT_ID, "Design experiment mismatch")
    gate.require(design["config_hash"] == files["config.json"] == files[config],
                 "W1 config mismatch")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("pins", type=Path)
    parser.add_argument("--claim", choices=["W1"])
    parser.add_argument("--version", choices=VERSIONS, default="v1")
    args = parser.parse_args()
    try:
        result = check(args.run, args.pins, args.claim, version=args.version)
    except (ValueError, KeyError, OSError, TypeError, OverflowError, subprocess.CalledProcessError) as exc:
        result = {"status": "HOLD", "evidence": "HOLD", "reason": str(exc)}
    print(json.dumps(result, sort_keys=True))
    return 0 if result["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())

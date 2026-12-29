"""Run exactly one predeclared CPU development job in a fresh local directory."""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
STAGES = {"T3": "E2_16_validity", "T4": "E5_01_review"}


def utc():
    return datetime.now(timezone.utc)


def git(*args):
    return subprocess.check_output(["git", *args], text=True, cwd=ROOT).strip()


def write(path, record):
    with path.open("x") as f:
        json.dump(record, f, sort_keys=True, indent=2, allow_nan=False)
        f.write("\n")


def sums(paths, root):
    return {p.relative_to(root).as_posix(): sha256(p.read_bytes()).hexdigest()
            for p in sorted(paths) if p.is_file()}


def tracked(paths):
    names = git("ls-files", "-z", "--", *paths).strip("\0").split("\0")
    return sums([ROOT / p for p in names], ROOT)


def run(args):
    stage = STAGES[args.stage]
    config = ROOT / "experiments" / stage / "protocol.json"
    start = utc()
    run_dir = ROOT / "outputs" / stage / start.strftime("run_%Y%m%d_%H%M%S_%f")
    run_dir.mkdir(exist_ok=False, parents=True)
    print(str(run_dir.relative_to(ROOT)), flush=True)
    start_clock = time.monotonic()
    status = 1
    try:
        plan = json.loads(config.read_bytes())
        paths = ["src/wms/study", "scripts/run_study.py", "docs/cpu_study/protocol.md",
                 f"experiments/{stage}", *plan["inputs"]]
        head = git("rev-parse", "HEAD")
        dirty = git("status", "--porcelain=v1", "--untracked-files=all")
        inputs = tracked(paths)
        command = [sys.executable, "-B", "-m", f"experiments.{stage}.run",
                   str(run_dir.relative_to(ROOT))]
        env = dict(os.environ)
        locked = {**dict.fromkeys(("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                                   "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"), "1"),
                  "CUDA_VISIBLE_DEVICES": "", "PYTHONHASHSEED": "0",
                  "PYTHONPATH": "src:.", "PYTHONNOUSERSITE": "1"}
        env.update(locked)
        env.pop("PYTHONOPTIMIZE", None)
        packages = sorted((entry.name, entry.version) for entry in importlib.metadata.distributions())
        write(run_dir / "packages.json", packages)
        write(run_dir / "inputs.json", inputs)
        write(run_dir / "plan.json", plan)
        meta = dict(stage=stage, purpose=args.purpose,
                    run=run_dir.name, start=start.isoformat(), head=head,
                    branch=git("branch", "--show-current"), dirty=bool(dirty),
                    command=["python", *command[1:]], seed=plan["seed"],
                    python=platform.python_version(), system=platform.system(),
                    arch=platform.machine(), cpus=os.cpu_count(), backend="CPU",
                    locked=locked, weighting=plan["weighting"])
        write(run_dir / "start.json", meta)
        if dirty or not inputs or not all((ROOT / path).exists() for path in paths):
            raise RuntimeError("refusing dirty checkout or missing inputs")
        with (run_dir / "console.log").open("x") as log:
            job = subprocess.run(command, env=env, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        if job.returncode:
            status = job.returncode
            raise RuntimeError(f"runner failed with {status}. Inspect console.log")
        if tracked(paths) != inputs or git("rev-parse", "HEAD") != head:
            raise RuntimeError("inputs or HEAD changed during the run")
        if not all((run_dir / file).is_file() for file in plan["artifacts"]):
            raise RuntimeError("incomplete outputs")
        status = 0
    except BaseException:
        with (run_dir / "failure.log").open("x") as error:
            traceback.print_exc(file=error)
        raise
    finally:
        write(run_dir / "receipt.json", dict(end=utc().isoformat(), exit=status,
              seconds=time.monotonic()-start_clock, files=sums(run_dir.rglob("*"), run_dir)))
    print(f"exit {status}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=STAGES)
    parser.add_argument("--purpose", choices=["development", "reproduction"], required=True)
    run(parser.parse_args())

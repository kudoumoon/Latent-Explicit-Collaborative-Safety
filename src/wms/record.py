"""Run provenance and immutable experiment directories."""
import csv
import hashlib
import importlib.metadata
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import cv2
import matplotlib
import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def git_state():
    def git(*args):
        return subprocess.run(["git", *args], cwd=ROOT, text=True, capture_output=True)
    head = git("rev-parse", "HEAD")
    branch = git("branch", "--show-current")
    status = git("status", "--porcelain", "--untracked-files=normal")
    return {"git_commit": head.stdout.strip() if head.returncode == 0 else None,
            "git_branch": branch.stdout.strip() if branch.returncode == 0 else None,
            "git_dirty": bool(status.stdout.strip()) if status.returncode == 0 else None,
            "git_status_porcelain": status.stdout.splitlines() if status.returncode == 0 else None}


def start_run(name, config, source):
    state = git_state()  # before outputs are created
    path = ROOT / "outputs" / name / datetime.now(timezone.utc).strftime("run_%Y%m%d_%H%M%S_%f")
    path.mkdir(parents=True, exist_ok=False)
    (path / "logs").mkdir()
    (path / "visualizations").mkdir()
    save_json(path / "config.json", config)
    try:
        import torch
        torch_version, cuda = torch.__version__, torch.version.cuda
    except ImportError:
        torch_version, cuda = None, None
    # This run uses CPU only. An unavailable device inventory is unknown,
    # not evidence that the machine has zero GPUs.
    gpu_error = None
    try:
        gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                                      text=True, stderr=subprocess.DEVNULL).splitlines()
    except (FileNotFoundError, PermissionError, subprocess.CalledProcessError) as exc:
        gpu, gpu_error = None, f"{type(exc).__name__}: {exc}"
    env = {**state, "git_status_scope": "before output directory creation", "start_utc": timestamp(),
           "end_utc": None, "command": " ".join([sys.executable, str(source), *sys.argv[1:]]),
           "source_sha256": hashlib.sha256(Path(source).read_bytes()).hexdigest(),
           "python": sys.version, "platform": platform.platform(), "numpy": np.__version__,
           "opencv": cv2.__version__, "matplotlib": matplotlib.__version__,
           "pybullet": importlib.metadata.version("pybullet"),
           "torch": torch_version, "cuda_runtime": cuda, "gpu_visible": gpu,
           "gpu_query_error": gpu_error, "gpu_used": False, "seed": config["seed"],
           "data_version": "procedural PyBullet scene",
           "model_weights": None}
    save_json(path / "environment_report.json", env)
    return path, env


def finish_run(path, env, rows, metrics, report, failure=None):
    env.update({"end_utc": timestamp(), "status": "FAIL" if failure else "PASS"})
    save_json(path / "environment_report.json", env)
    save_json(path / "metrics.json", metrics)
    if rows:
        with (path / "results.csv").open("x", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    (path / "report.md").write_text(report, encoding="utf-8")
    if failure:
        (path / "logs" / "failure.txt").write_text(failure, encoding="utf-8")
    (path / "logs" / "run.log").write_text(
        f"start_utc={env['start_utc']}\nend_utc={env['end_utc']}\nstatus={env['status']}\n"
        + (f"failure={failure}\n" if failure else ""), encoding="utf-8")

"""Verify the published CPU study from a full Git clone. No GPU or network."""
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT/"docs/cpu_study"
BASE = "cd185c6c70aa8dbcbd448e7ab6b8bf16c91e7dec"
sys.path[:0] = [str(ROOT/"src"), str(ROOT), str(ROOT/"tests")]
from scripts.check_public import check_links
from wms.study.cli import certificate
from wms.study.reporting import strict_json


def run(script, *options):
    subprocess.run([sys.executable, "-I", "-B", "-S", script, *options], cwd=ROOT, check=True)


def historical():
    subprocess.run(["git", "cat-file", "-e", BASE+"^{commit}"], cwd=ROOT, check=True)
    # Require the original paths and bytes, while allowing later additions.
    changed = subprocess.check_output(
        ["git", "diff", "--name-only", "--no-renames", "--diff-filter=DMRT", BASE,
         "--", "E4 v1", "experiments", "outputs", "docs/goal", "src/wms", "configs", "tests"],
        cwd=ROOT)
    if changed:
        raise ValueError(f"frozen tracked files were altered or deleted: {changed.decode()}")
    run("scripts/check_study_history.py")
    run("scripts/recount_study.py")
    run("scripts/check_public.py")
    run("docs/goal/E4_67C20/verify.py")


def cpu():
    for stage in ("T3", "T4"):
        run("scripts/verify_study_runs.py", stage)
    with tempfile.TemporaryDirectory() as temp:
        dest = Path(temp)/"results"
        run("scripts/study_score.py", "recount", "--out", str(dest))
        for name in ("ablation_design.json", "inputs.json", "counts.csv", "paired.csv"):
            if (dest/name).read_bytes() != (STUDY/"results/T5"/name).read_bytes():
                raise ValueError(f"T5 score mismatch: {name}")
        # Re-read the JSONL panel via the distribution, without the working tree on sys.path.
        app, kept = Path(temp)/"lecs.pyz", Path(temp)/"review"
        run("scripts/build_study_app.py", "--out", str(app))
        run(str(app), "--out", str(kept))
        for name in ("report.json", "counts.csv", "paired.csv"):
            if (dest/name).read_bytes() != (kept/"results"/name).read_bytes():
                raise ValueError(f"T9 export mismatch: {name}")
    run("scripts/study_data.py", "audit")
    run("scripts/study_example.py")
    config = strict_json((ROOT/"configs/cpu_study/wall_177.json").read_bytes())
    if certificate(config)["proof"]["decision"] != "PASS":
        raise ValueError("archived wall movement changed")
    for file in sorted(STUDY.rglob("*.md")):
        check_links(file.relative_to(ROOT).as_posix())
    # Intake arrays require NumPy and run in the separate full suite.
    names = ("test_lecs_relations", "test_lecs_physical", "test_lecs_review",
             "test_lecs_bills", "test_lecs_scoring", "test_lecs_package")
    suite = unittest.defaultTestLoader.loadTestsFromNames(names)
    result = unittest.TextTestRunner().run(suite)
    if not result.wasSuccessful() or result.skipped:
        raise ValueError("unverified core tests")
    print("CPU study verified. Development evidence only. No private package, training or live execution.")


if __name__ == "__main__":
    if sys.version_info < (3, 10):
        sys.exit("Python 3.10+ required")
    historical()
    cpu()

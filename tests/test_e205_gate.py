"""Synthetic W1 records, using the existing gate's disposable Git fixture."""

import json
import shutil
import subprocess
import sys
import unittest

from scripts import e19_gate as base
from scripts import e205_gate as gate

if __package__:
    from . import test_e19_gate as fixtures
else:
    import test_e19_gate as fixtures


class WriteGateTests(unittest.TestCase):
    def setUp(self):
        self.case = fixtures.AdmissionTests()
        self.addCleanup(self.case.doCleanups)
        self.case.setUp()

    def prepare(self, version="v1", **design_changes):
        case = self.case
        exp = "experiments/E2_05_write"
        config = b'{"id":"E2.05-W1","k":4}'
        del case.files["code/" + case.source]
        del case.files[base.DESIGN_REVIEW]
        case.design.update(experiment_id="E2.05-W1", config_hash=base.sha(config))
        case.design.update(design_changes)
        case.files[f"design_review/{version}.json"] = case.design
        case.files["config.json"] = config
        case.files["checks.json"].update(n_rows=24960, n_episodes=240, frames=3840)
        case.files["metrics.json"]["hypotheses"] = {"W1": {"outcome": "SUPPORTED"}}
        for path, data in {f"{exp}/run.py": b"# runner", f"{exp}/door.py": b"# door",
                           f"{exp}/config.json": config, "src/wms/evidence.py": b"# evidence"}.items():
            fixtures.write(case.root / path, data)
            case.files["code/" + path] = data
        fixtures.write(case.root / exp / "design.md", case.files["design.md"])
        fixtures.write(case.root / exp / f"preflight/{version}.json", case.design)
        base.git(case.root, "add", "experiments", "src")
        base.git(case.root, "-c", "user.name=fixture", "-c", "user.email=test@example.invalid",
                 "-c", "commit.gpgsign=false", "commit", "-qm", "W1 fixture")
        case.identity.update(experiment_id="E2.05-W1",
                             reviewed_commit=base.git(case.root, "rev-parse", "HEAD").decode().strip())
        case.review.update(case.identity, supported_claims=["W1"])

    def check(self, claim=None, version="v1"):
        self.case.seal()
        return gate.check(self.case.run, self.case.pins, claim, self.case.root, version=version)

    def test_valid_and_isolated(self):
        self.prepare()
        self.assertEqual(self.check("W1")["status"], "PASS")
        self.assertNotIn("E2.05-W1", base.PROFILES)
        with self.assertRaisesRegex(ValueError, "Invalid run identity"):
            self.case.check()

    def test_cli(self):
        self.prepare()
        scripts = self.case.root / "scripts"
        scripts.mkdir()
        for module in (base, gate):
            shutil.copy(module.__file__, scripts)
        command = [sys.executable, "scripts/e205_gate.py", self.case.run, self.case.pins, "--claim", "W1"]
        for code, status in ((0, "PASS"), (1, "HOLD")):
            if status == "HOLD":
                self.case.files["config.json"] += b"\n"
            self.case.seal()
            result = subprocess.run(command, cwd=self.case.root, capture_output=True, text=True)
            self.assertEqual(result.returncode, code, result.stderr)
            self.assertEqual(json.loads(result.stdout)["status"], status)

    def test_reject_e19_run(self):
        with self.assertRaisesRegex(ValueError, "Wrong experiment"):
            self.check()

    def test_version_must_be_selected(self):
        self.prepare("v2")
        with self.assertRaisesRegex(ValueError, "Missing snapshot"):
            self.check()
        self.assertEqual(self.check("W1", "v2")["status"], "PASS")

    def test_wrong_review_experiment(self):
        self.prepare(experiment_id="E19-P4")
        with self.assertRaisesRegex(ValueError, "Design experiment"):
            self.check()

    def test_wrong_review_config_hash(self):
        self.prepare(config_hash="0" * 64)
        with self.assertRaisesRegex(ValueError, "config mismatch"):
            self.check()

    def test_run_config_differs_from_reviewed_code(self):
        self.prepare()
        self.case.files["config.json"] += b"\n"
        with self.assertRaisesRegex(ValueError, "config mismatch"):
            self.check()

    def test_missing_archived_source(self):
        self.prepare()
        for name in [path for path in self.case.files if path.startswith("code/")]:
            with self.subTest(name=name):
                data = self.case.files.pop(name)
                (self.case.run / name).unlink(missing_ok=True)
                with self.assertRaisesRegex(ValueError, "Missing .*snapshot"):
                    self.check()
                self.case.files[name] = data

    def test_wrong_scope(self):
        self.prepare()
        self.case.files["checks.json"]["n_rows"] -= 1
        with self.assertRaisesRegex(ValueError, "scope"):
            self.check()

    def test_negative_evidence_does_not_admit_claim(self):
        self.prepare()
        self.case.files["metrics.json"]["hypotheses"]["W1"]["outcome"] = "REFUTED"
        self.case.review["supported_claims"] = []
        self.assertEqual(self.check()["status"], "PASS")
        self.assertEqual(self.check("W1")["status"], "HOLD")


if __name__ == "__main__":
    unittest.main()

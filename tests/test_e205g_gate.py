"""Synthetic G1 evidence in the shared gate's disposable Git fixture."""

import json
import shutil
import subprocess
import sys
import unittest

from scripts import e19_gate as base
from scripts import e205g_gate as gate

if __package__:
    from . import test_e19_gate as fixtures
else:
    import test_e19_gate as fixtures


class RouteGateTests(unittest.TestCase):
    def setUp(self):
        self.case = fixtures.AdmissionTests()
        self.addCleanup(self.case.doCleanups)
        self.case.setUp()

    def prepare(self, **design_changes):
        case = self.case
        exp = "experiments/E2_05_route"
        config = b'{"id":"E2.05-G1"}'
        del case.files["code/" + case.source]
        del case.files[base.DESIGN_REVIEW]
        case.design.update(experiment_id="E2.05-G1", config_hash=base.sha(config))
        case.design.update(design_changes)
        case.files["design_review/v1.json"] = case.design
        case.files["config.json"] = config
        case.files["checks.json"].update(n_rows=131040, n_episodes=240, frames=6000)
        case.files["metrics.json"]["hypotheses"] = {
            "G1": {"outcome": "SUPPORTED"},
        }
        sources = {
            f"{exp}/run.py": b"# runner",
            f"{exp}/route_g.py": b"# route",
            f"{exp}/config.json": config,
            "experiments/E2_05_write/door.py": b"# door",
            "experiments/E2_05_write/score.py": b"# score",
            "src/wms/evidence.py": b"# evidence",
        }
        for module in ("revisit", "stream", "archive", "keep"):
            sources[f"experiments/E2_05_keep/{module}.py"] = f"# {module}".encode()
        for path, data in sources.items():
            fixtures.write(case.root / path, data)
            case.files["code/" + path] = data
        fixtures.write(case.root / exp / "design.md", case.files["design.md"])
        fixtures.write(case.root / exp / "preflight/v1.json", case.design)
        base.git(case.root, "add", "experiments", "src")
        base.git(case.root, "-c", "user.name=fixture", "-c", "user.email=test@example.invalid",
                 "-c", "commit.gpgsign=false", "commit", "-qm", "G1 fixture")
        case.identity.update(experiment_id="E2.05-G1",
                             reviewed_commit=base.git(case.root, "rev-parse", "HEAD").decode().strip())
        case.review.update(case.identity, supported_claims=["G1"])

    def check(self, claim=None):
        self.case.seal()
        return gate.check(self.case.run, self.case.pins, claim, self.case.root)

    def test_positive_claim_and_isolated_profile(self):
        self.prepare()
        result = self.check("G1")
        self.assertEqual(result["status"], "PASS")
        self.assertEqual(result["admitted_claims"], ["G1"])
        self.assertNotIn("E2.05-G1", base.PROFILES)
        with self.assertRaisesRegex(ValueError, "Invalid run identity"):
            self.case.check()

    def test_positive_claim_requires_review_support(self):
        self.prepare()
        self.case.review["supported_claims"] = []
        result = self.check("G1")
        self.assertEqual((result["status"], result["evidence"]), ("HOLD", "PASS"))
        self.assertEqual(result["admitted_claims"], [])

    def test_review_alone_cannot_override_refutation(self):
        self.prepare()
        self.case.files["metrics.json"]["hypotheses"]["G1"]["outcome"] = "REFUTED"
        result = self.check("G1")
        self.assertEqual((result["status"], result["evidence"]), ("HOLD", "PASS"))
        self.assertEqual(result["admitted_claims"], [])

    def test_negative_evidence_passes_without_admitting_claim(self):
        self.prepare()
        self.case.review["supported_claims"] = []
        for outcome in ("REFUTED", "INCONCLUSIVE"):
            with self.subTest(outcome=outcome):
                self.case.files["metrics.json"]["hypotheses"]["G1"]["outcome"] = outcome
                result = self.check()
                self.assertEqual(result["status"], "PASS")
                self.assertEqual(result["admitted_claims"], [])
                result = self.check("G1")
                self.assertEqual((result["status"], result["evidence"]), ("HOLD", "PASS"))

    def test_reject_other_experiment(self):
        with self.assertRaisesRegex(ValueError, "Wrong experiment"):
            self.check()

    def test_wrong_design_experiment(self):
        self.prepare(experiment_id="E2.05-W1")
        with self.assertRaisesRegex(ValueError, "Design experiment"):
            self.check()

    def test_wrong_preflight_config_hash(self):
        self.prepare(config_hash="0" * 64)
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

    def test_resealed_dependency_still_checked_against_git(self):
        self.prepare()
        self.case.files["code/experiments/E2_05_route/route_g.py"] += b" changed"
        with self.assertRaisesRegex(ValueError, "Source mismatch"):
            self.check()

    def test_wrong_scope_or_hypotheses(self):
        self.prepare()
        checks = self.case.files["checks.json"]
        for name in ("n_rows", "n_episodes", "frames"):
            with self.subTest(name=name):
                checks[name] -= 1
                with self.assertRaisesRegex(ValueError, "scope"):
                    self.check()
                checks[name] += 1
        self.case.files["metrics.json"]["hypotheses"]["K_INDEX"] = {"outcome": "REFUTED"}
        with self.assertRaisesRegex(ValueError, "Hypothesis mismatch"):
            self.check()

    def test_cli_status_and_run_config_mismatch(self):
        self.prepare()
        scripts = self.case.root / "scripts"
        scripts.mkdir()
        for module in (base, gate):
            shutil.copy(module.__file__, scripts)
        command = [sys.executable, "-B", "scripts/e205g_gate.py", self.case.run, self.case.pins]
        for status, evidence in (("PASS", "PASS"), ("HOLD", "PASS"), ("HOLD", "HOLD")):
            with self.subTest(status=status, evidence=evidence):
                if evidence == "HOLD":
                    self.case.files["config.json"] += b"\n"
                elif status == "HOLD":
                    self.case.review["supported_claims"] = []
                self.case.seal()
                result = subprocess.run([*command, "--claim", "G1"], cwd=self.case.root,
                                        capture_output=True, text=True)
                self.assertEqual(result.returncode, 0 if status == "PASS" else 1, result.stderr)
                data = json.loads(result.stdout)
                self.assertEqual((data["status"], data["evidence"]), (status, evidence))
                if evidence == "HOLD":
                    self.assertIn("config mismatch", data["reason"])


if __name__ == "__main__":
    unittest.main()

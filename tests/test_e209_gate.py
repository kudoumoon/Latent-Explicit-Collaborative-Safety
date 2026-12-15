"""Synthetic E2.09-V evidence in a disposable Git repository."""

import unittest

from scripts import e19_gate as base, e209_gate as gate

if __package__:
    from . import test_e19_gate as fixtures
else:
    import test_e19_gate as fixtures


class E209GateTests(unittest.TestCase):
    def setUp(self):
        c = self.case = fixtures.AdmissionTests()
        self.addCleanup(c.doCleanups)
        c.setUp()
        del c.files["code/" + c.source], c.files[base.DESIGN_REVIEW]
        config = b'{"id":"E2.09-V"}'
        c.design.update(experiment_id="E2.09-V", config_hash=base.sha(config))
        c.files["design_review/v1.json"] = c.design
        c.files["checks.json"].update(n_rows=102816, n_episodes=192, frames=5832)
        c.files["metrics.json"]["hypotheses"] = {"EXTRA": {"outcome": "SUPPORTED"}}
        c.files.update({"config.json": config, "visits.csv": b"visits", "events.csv": b"events"})
        for name in gate.SOURCES:
            data = {"config.json": config, "design.md": c.files["design.md"]}.get(
                name.split("/")[-1], b"# fixture")
            fixtures.write(c.root / name.removeprefix("code/"), data)
            c.files[name] = data
        c.identity.update(experiment_id="E2.09-V")
        c.review.update(supported_claims=["EXTRA"])
        self.commit_design()

    def commit_design(self):
        c = self.case
        fixtures.write(c.root / "experiments/E2_09_verify/preflight/v1.json", c.design)
        base.git(c.root, "add", "experiments", "src")
        base.git(c.root, "-c", "user.name=fixture", "-c", "user.email=test@example.invalid",
                 "-c", "commit.gpgsign=false", "commit", "-qm", "verify fixture")
        c.identity["reviewed_commit"] = base.git(c.root, "rev-parse", "HEAD").decode().strip()
        c.review.update(c.identity)

    def check(self, claim=None):
        c = self.case
        return gate.check(c.run, c.pins, claim, c.root)

    def test_positive_and_isolated(self):
        self.case.seal()
        result = self.check("EXTRA")
        self.assertEqual(result["status"], "PASS")
        self.assertEqual(result["admitted_claims"], ["EXTRA"])
        self.assertNotIn("E2.09-V", base.PROFILES)
        with self.assertRaisesRegex(ValueError, "Invalid run identity"):
            self.case.check()

    def test_negative_evidence_passes_claim_held(self):
        c = self.case
        c.files["metrics.json"]["hypotheses"]["EXTRA"]["outcome"] = "REFUTED"
        c.review["supported_claims"] = []
        c.seal()
        self.assertEqual(self.check()["status"], "PASS")
        result = self.check("EXTRA")
        self.assertEqual(result["status"], "HOLD")
        self.assertEqual(result["evidence"], "PASS")
        self.assertEqual(result["admitted_claims"], [])

    def test_missing_even_when_resealed(self):
        c = self.case
        for name in ("results.csv", "visits.csv", "events.csv", "code/src/wms/spatial.py",
                     "code/experiments/E2_08_memory/metrics.py", "code/experiments/E2_09_verify/design.md"):
            with self.subTest(name=name):
                data = c.files.pop(name)
                (c.run / name).unlink(missing_ok=True)
                c.seal()
                with self.assertRaisesRegex(ValueError, "Missing"):
                    self.check()
                c.files[name] = data

    def test_tampered_results(self):
        self.case.seal()
        (self.case.run / "results.csv").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "Digest mismatch: results.csv"):
            self.check()

    def test_self_audit(self):
        c = self.case
        c.decisions[base.AUDIT]["session_id"] = c.roles["audit"] = c.roles["author"]
        c.seal()
        with self.assertRaisesRegex(ValueError, "independent"):
            self.check()

    def test_stale_source_even_when_resealed(self):
        self.case.files["code/experiments/E2_08_memory/evaluate.py"] = b"# old"
        self.case.seal()
        with self.assertRaisesRegex(ValueError, "Source mismatch"):
            self.check()

    def test_stale_review(self):
        self.case.review["reviewed_commit"] = "0" * 40
        self.case.seal()
        with self.assertRaisesRegex(ValueError, "Review mismatch: reviewed_commit"):
            self.check()

    def test_design_bindings(self):
        c = self.case
        for key in ("experiment_id", "config_hash", "design_hash"):
            with self.subTest(key=key):
                original = c.design[key]
                c.design[key] = "stale"
                self.commit_design()
                c.seal()
                with self.assertRaisesRegex(ValueError, "mismatch"):
                    self.check()
                c.design[key] = original

    def test_config_must_be_the_reviewed_copy(self):
        self.case.files["config.json"] = b"{}"
        self.case.seal()
        with self.assertRaisesRegex(ValueError, "config mismatch"):
            self.check()

    def test_unresolved_revisions(self):
        self.case.review["required_revisions"] = ["Correct failure counts"]
        self.case.seal()
        with self.assertRaisesRegex(ValueError, "Unresolved revisions"):
            self.check()

    def test_scope_and_matched_inputs(self):
        c = self.case
        checks = c.files["checks.json"]
        for key in ("n_rows", "n_episodes", "frames", "current_matched"):
            with self.subTest(key=key):
                original = checks[key]
                checks[key] = False if key == "current_matched" else original - 1
                c.seal()
                with self.assertRaisesRegex(ValueError, "scope"):
                    self.check()
                checks[key] = original


if __name__ == "__main__":
    unittest.main()

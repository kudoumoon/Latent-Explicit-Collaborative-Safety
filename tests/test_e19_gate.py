"""Offline gate tests with synthetic records and a disposable Git repository."""

import json
import subprocess
import tempfile
import unittest
from pathlib import Path

from scripts import e19_gate as gate


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(value if isinstance(value, bytes) else json.dumps(value).encode())


class AdmissionTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.run = self.root / "run_fixture"
        self.pins = self.root / "pins.json"
        self.roles = {role: "/root/" + role for role in gate.ROLES}
        self.roles["author"] = "/root"
        self.source = gate.EXPERIMENT + "/probe.py"
        self.design = {"design_decision": "PASS", "design_hash": gate.sha(b"example"),
                       "reviewer_session_id": self.roles["design"]}
        self.files = {"design.md": b"example", gate.DESIGN_REVIEW: self.design,
                      "code/" + self.source: b"# example", "checks.json": dict(
                          complete=True, unique=True, order_invariant=True, current_matched=True,
                          n_rows=2560, n_episodes=128, frames=4096),
                      "metrics.json": {"hypotheses": {"H1": {"outcome": "SUPPORTED"},
                                                      "H2": {"outcome": "REFUTED"}}}}
        for name in ("results.csv", "execution.csv", "config.json", "input_manifest.json",
                     "environment_report.json", "clusters.csv", "report.md"):
            self.files[name] = b"fixture"
        write(self.root / self.source, b"# example")
        write(self.root / gate.EXPERIMENT / "design.md", b"example")
        write(self.root / gate.EXPERIMENT / "preflight/v2.json", self.design)
        gate.git(self.root, "init", "-q")
        gate.git(self.root, "add", "experiments")
        gate.git(self.root, "-c", "user.name=fixture", "-c", "user.email=test@example.invalid",
                 "-c", "commit.gpgsign=false", "commit", "-qm", "fixture")
        self.identity = {"experiment_id": "E19-P1", "run_id": self.run.name,
                         "design_hash": self.design["design_hash"],
                         "reviewed_commit": gate.git(self.root, "rev-parse", "HEAD").decode().strip()}
        self.review = {**self.identity, "reviewer_session_id": self.roles["review"],
                       "review_decision": "PASS", "supported_claims": ["H1"],
                       "dimension_scores": dict.fromkeys(("soundness","presentation","originality","significance"), 3),
                       "scientific_integrity_status": "PASS", "reproducibility_status": "PASS",
                       "critical_issues": [], "major_issues": []}
        self.review.update(summary="fixture", evidence_references=["results.csv"], reviewed_at="fixture",
                           strengths=[], weaknesses=[], minor_issues=[], required_revisions=[],
                           unsupported_claims=[], confidence=3)
        self.decisions = {gate.REVIEW: self.review, gate.REPORT: b"fixture review",
                          gate.AUDIT: {"status": "PASS", "session_id": self.roles["audit"]},
                          gate.REPRO: {"status": "PASS", "session_id": self.roles["reproduction"]}}

    def seal(self):
        def save(records):
            digests = {}
            for name, data in records.items():
                write(self.run / name, data)
                digests[name] = gate.sha((self.run / name).read_bytes())
            return digests

        manifest = {**self.identity, "author_session_id": "/root", "files": save(self.files)}
        snapshot = save({gate.MANIFEST: manifest})[gate.MANIFEST]
        decisions = {k: {"snapshot_hash": snapshot, **v} if isinstance(v, dict) else v
                     for k, v in self.decisions.items()}
        write(self.pins, {"roles": self.roles, "snapshot_hash": snapshot, "files": save(decisions)})

    def check(self, claim=None):
        return gate.check(self.run, self.pins, claim, self.root)

    def test_valid(self):
        self.seal()
        self.assertEqual(self.check("H1")["status"], "PASS")

    def test_wrong_scope(self):
        self.files["checks.json"]["frames"] -= 1
        self.seal()
        with self.assertRaisesRegex(ValueError, "scope"):
            self.check()

    def test_cross_profile(self):
        self.check_profile("E19-P2", "C1")

    def test_corner_profile(self):
        self.check_profile("E19-P3", "F1")

    def check_profile(self, experiment_id, claim):
        exp, doc, entry, _, totals = gate.PROFILES[experiment_id]
        self.files[doc] = self.files.pop(gate.DESIGN_REVIEW)
        self.files[f"code/{exp}/{entry}"] = self.files.pop("code/" + self.source)
        self.files["metrics.json"]["hypotheses"] = {claim: {"outcome": "SUPPORTED"}}
        self.files["checks.json"].update(zip(("n_rows", "n_episodes", "frames"), totals))
        write(self.root / exp / entry, b"# example")
        write(self.root / exp / "design.md", b"example")
        write(self.root / exp / "preflight/v1.json", self.design)
        gate.git(self.root, "add", "experiments")
        gate.git(self.root, "-c", "user.name=fixture", "-c", "user.email=test@example.invalid",
                 "-c", "commit.gpgsign=false", "commit", "-qm", "cross fixture")
        self.identity.update(experiment_id=experiment_id,
                             reviewed_commit=gate.git(self.root, "rev-parse", "HEAD").decode().strip())
        self.review.update(self.identity, supported_claims=[claim])
        self.seal()
        self.assertEqual(self.check(claim)["status"], "PASS")
        self.assertEqual(self.check("H1")["status"], "HOLD")

    def test_missing(self):
        del self.decisions[gate.REPORT]
        self.seal()
        with self.assertRaisesRegex(ValueError, "Missing independent pins"):
            self.check()

    def test_invalid(self):
        self.files["checks.json"] = {"complete": "true"}
        self.seal()
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            self.check()

    def test_wrong_version_even_after_resealing(self):
        self.files["code/" + self.source] = b"# wrong version"
        self.seal()
        with self.assertRaisesRegex(ValueError, "Source mismatch"):
            self.check()

    def test_tamper(self):
        self.seal()
        write(self.run / "metrics.json", {})
        with self.assertRaisesRegex(ValueError, "Digest mismatch"):
            self.check()

    def test_post_review_change(self):
        self.seal()
        write(self.run / gate.REPORT, b"rewritten review")
        with self.assertRaisesRegex(ValueError, "Digest mismatch"):
            self.check()

    def test_invalid_dimension(self):
        self.review["dimension_scores"]["soundness"] = 10
        self.seal()
        with self.assertRaisesRegex(ValueError, "scores"):
            self.check()

    def test_self_sign(self):
        self.review["reviewer_session_id"] = self.roles["review"] = "/root"
        self.seal()
        with self.assertRaisesRegex(ValueError, "independent"):
            self.check()

    def test_stale_decisions(self):
        for path in (gate.REVIEW, gate.REPRO, gate.AUDIT):
            with self.subTest(path=path):
                self.decisions[path]["snapshot_hash"] = "0" * 64
                self.seal()
                with self.assertRaises(ValueError):
                    self.check()
                del self.decisions[path]["snapshot_hash"]

    def test_negative_evidence_accepted_claim_held(self):
        self.review["supported_claims"] = []
        self.files["metrics.json"]["hypotheses"]["H1"]["outcome"] = "INCONCLUSIVE"
        self.seal()
        self.assertEqual(self.check()["status"], "PASS")
        self.assertEqual(self.check("H2")["status"], "HOLD")

    def test_both_approval_and_support_required(self):
        self.review["supported_claims"] = ["H2"]
        self.seal()
        self.assertEqual(self.check()["admitted_claims"], [])
        for claim in ("H1", "H2"):
            self.assertEqual(self.check(claim)["status"], "HOLD")

    def test_unlisted_evidence(self):
        self.seal()
        write(self.run / "extra", b"late file")
        with self.assertRaisesRegex(ValueError, "Unmatched files"):
            self.check()

    def test_duplicate_key(self):
        self.seal()
        self.pins.write_bytes(b'{"roles": {}, "roles": {}}')
        with self.assertRaisesRegex(ValueError, "Duplicate JSON key"):
            self.check()


if __name__ == "__main__":
    unittest.main()

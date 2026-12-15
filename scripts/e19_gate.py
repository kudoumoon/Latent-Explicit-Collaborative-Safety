"""Read-only E19-P1 through E19-P4 admission check. The caller supplies independently trusted pins."""

import argparse
import hashlib
import json
import math
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT = "experiments/E1_9_continuous"
MANIFEST = "snapshot_manifest.json"
DESIGN_REVIEW = "design_review/v2.json"
AUDIT = "integrity_audit/decision.json"
REPRO = "reproduction/decision.json"
REVIEW = "reviews/round_01/review_decision.json"
REPORT = "reviews/round_01/ICML_REVIEW.md"
ROLES = {"author", "design", "audit", "reproduction", "review"}
PROFILES = {
    "E19-P4": ("experiments/E1_9_pairs", "design_review/v1.json", "pairs.py",
               {"R1"}, (23520, 160, 6880)),
    "E19-P1": (EXPERIMENT, DESIGN_REVIEW, "probe.py", {"H1", "H2"}, (2560, 128, 4096)),
    "E19-P3": ("experiments/E1_9_corner", "design_review/v1.json", "corner.py",
               {"F1"}, (26880, 160, 6880)),
    "E19-P2": ("experiments/E1_9_cross", "design_review/v1.json", "cross.py",
               {"C1"}, (16640, 160, 6880)),
}
CLAIMS = set.union(*(profile[3] for profile in PROFILES.values()))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def unique_object(items):
    result = {}
    for key, value in items:
        require(key not in result, f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def parse(data):
    obj = json.loads(data, object_pairs_hook=unique_object, parse_constant=invalid_number)
    require(isinstance(obj, dict), "Expected a JSON object")
    return obj


def invalid_number(token):
    raise ValueError(f"Invalid JSON number: {token}")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def git(root, *args):
    return subprocess.run(["git", "--no-replace-objects", *args], cwd=root, check=True,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE).stdout


def check_files(run, files, pinned, commit, root, profile):
    experiment, design_review, entry, _, _ = profile
    require(isinstance(files, dict) and isinstance(pinned, dict), "Expected digest maps")
    required = {"design.md", design_review, "checks.json", "metrics.json",
                f"code/{experiment}/{entry}", "results.csv", "execution.csv", "config.json",
                "input_manifest.json", "environment_report.json", "clusters.csv", "report.md"}
    require(required <= files.keys(), "Missing snapshot evidence")
    require({AUDIT, REPRO, REVIEW, REPORT} <= pinned.keys(), "Missing independent pins")
    require(not files.keys() & pinned.keys(), "Snapshot and review files overlap")
    expected = set(files) | set(pinned)
    require(MANIFEST not in expected, "Manifest must be pinned externally")
    actual = set()
    for path in run.rglob("*"):
        require(not path.is_symlink(), f"Redirected evidence: {path}")
        if not path.is_dir():
            require(path.is_file(), f"Invalid file: {path}")
            actual.add(path.relative_to(run).as_posix())
    require(actual == expected | {MANIFEST}, f"Unmatched files: {actual ^ (expected | {MANIFEST})}")

    originals = {"design.md": f"{experiment}/design.md",
                 design_review: f"{experiment}/preflight/{Path(design_review).name}"}
    local = {}
    if profile == PROFILES["E19-P4"]:
        local = parse((run/"sources.json").read_bytes())
        required_sources = {f"{experiment}/{p}" for p in
                            ("run.py", "pairs.py", "panel.py", "design.md", "config.json", "preflight/v1.json")}
        required_sources.update({"scripts/e19_gate.py", "tests/test_pairs.py", "src/wms/evidence.py",
                                 "experiments/E1_9_corner/corner.py", "experiments/E1_9_cross/cross.py"})
        require(required_sources <= local.keys() and
                all(files.get("code/"+k) == h for k,h in local.items()), "Invalid P4 code snapshot")
        require(files["config.json"] == local[experiment+"/config.json"], "Wrong config")
        require(parse((run/"upstream.json").read_bytes())["admitted_claims"] == ["F1"], "Missing F1")
    documents = {}
    for name, digest in {**files, **pinned}.items():
        path = run / name
        if name in originals or name.startswith("code/"):
            source = originals.get(name, name.removeprefix("code/"))
            if local and (source.startswith(experiment+"/") or source in {"tests/test_pairs.py","scripts/e19_gate.py"}):
                require(local[source] == digest, f"Local delta mismatch: {name}")
            else:
                require(sha(git(root, "cat-file", "blob", f"{commit}:{source}")) == digest,
                    f"Source mismatch: {name}")
        if name in {"checks.json", "metrics.json", design_review, AUDIT, REPRO, REVIEW, REPORT}:
            data = path.read_bytes()
            require(sha(data) == digest, f"Digest mismatch: {name}")
            if name == REPORT:
                require(data.decode("utf-8").strip(), "Empty review")
            else:
                documents[name] = parse(data)
        else:
            h = hashlib.sha256()
            with path.open("rb") as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    h.update(block)
            require(h.hexdigest() == digest, f"Digest mismatch: {name}")
    return documents


def check(run, pins_path, claim=None, root=ROOT):
    run, pins_path = Path(run).resolve(), Path(pins_path).resolve()
    require(not pins_path.is_relative_to(run), "Pins must be external")
    pins = parse(pins_path.read_bytes())
    roles = pins["roles"]
    require(isinstance(roles, dict) and roles.keys() == ROLES, "Invalid role map")
    require(all(isinstance(x, str) and x and x.strip() == x for x in roles.values())
            and len(set(roles.values())) == len(ROLES), "Roles must be independent")
    require(roles["author"] == "/root", "Author mismatch")
    raw = (run / MANIFEST).read_bytes()
    snapshot = sha(raw)
    require(snapshot == pins["snapshot_hash"], "Snapshot changed")
    manifest = parse(raw)
    require(manifest["experiment_id"] in PROFILES and manifest["run_id"] == run.name
            and manifest["author_session_id"] == roles["author"], "Invalid run identity")
    commit = manifest["reviewed_commit"]
    require(isinstance(commit, str) and re.fullmatch("[0-9a-f]{40}", commit)
            and git(root, "rev-parse", "--verify", commit + "^{commit}").decode().strip() == commit,
            "Invalid reviewed commit")
    profile = PROFILES[manifest["experiment_id"]]
    _, design_review, _, claims, totals = profile
    if manifest["experiment_id"] == "E19-P4":
        require(commit == "33dda2c67d57e7b37b4292955a31d2b07fa5e9b0" and
                pins["source_hash"] == manifest["files"]["sources.json"] == sha((run/"sources.json").read_bytes())
                and roles["design"] == "/root/p4_pre", "Wrong P4 base or delta")
        require(sha((run/design_review).read_bytes()) == "24cdda44e6b1829ee26221a88242cd6271c0ff824287d7d27ce2d2471f792204",
                "Unrecognized design review")
    docs = check_files(run, manifest["files"], pins["files"], commit, root, profile)
    design = docs[design_review]
    require(design["design_decision"] == "PASS" and design["reviewer_session_id"] == roles["design"]
            and design["design_hash"] == manifest["design_hash"] == manifest["files"]["design.md"],
            "Design approval mismatch")
    require(docs["checks.json"]["complete"] is True, "Incomplete run")
    checks = docs["checks.json"]
    require(all(checks[k] is True for k in ("unique", "order_invariant", "current_matched"))
            and tuple(checks[k] for k in ("n_rows", "n_episodes", "frames")) == totals,
            "Evidence scope mismatch")
    require(set(docs["metrics.json"]["hypotheses"]) == claims, "Hypothesis mismatch")
    for role, path in (("audit", AUDIT), ("reproduction", REPRO)):
        decision = docs[path]
        require(decision["status"] == "PASS" and decision["session_id"] == roles[role]
                and decision["snapshot_hash"] == snapshot, f"Invalid {role} decision")
    review = docs[REVIEW]
    for key in ("experiment_id", "run_id", "reviewed_commit", "design_hash"):
        require(review[key] == manifest[key], f"Review mismatch: {key}")
    require(review["snapshot_hash"] == snapshot and review["reviewer_session_id"] == roles["review"],
            "Stale or misattributed review")
    require(review["review_decision"] == review["scientific_integrity_status"]
            == review["reproducibility_status"] == "PASS"
            and review["critical_issues"] == review["major_issues"] == [], "Unresolved review")
    scores = review["dimension_scores"]
    require(isinstance(scores, dict) and {k.lower() for k in scores} == {"soundness", "presentation", "originality", "significance"}
            and all(k.strip() and type(v) in (int, float) and math.isfinite(v) and v in (1,2,3,4)
                    for k, v in scores.items()), "Invalid dimension scores")
    for field in ("reviewed_at", "summary", "strengths", "weaknesses", "minor_issues",
                  "required_revisions", "unsupported_claims", "confidence", "evidence_references"):
        require(field in review and review[field] is not None, f"Missing review field {field}")
    require(review["summary"] and review["evidence_references"], "No review evidence")
    supported = review["supported_claims"]
    require(isinstance(supported, list) and set(supported) <= claims
            and len(set(supported)) == len(supported), "Invalid supported claims")
    admitted = []
    for key in sorted(claims):
        outcome = docs["metrics.json"]["hypotheses"][key]["outcome"]
        require(outcome in {"SUPPORT", "SUPPORTED", "REFUTE", "REFUTED", "INCONCLUSIVE"},
                f"Invalid outcome: {key}")
        if key in supported and outcome in {"SUPPORT", "SUPPORTED"}:
            admitted.append(key)
    allowed = claim is None or claim in admitted
    return {"status": "PASS" if allowed else "HOLD",
            "reason": "Verified evidence" if allowed else f"No reviewed positive support for {claim}",
            "evidence": "PASS", "admitted_claims": admitted, "snapshot_hash": snapshot}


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

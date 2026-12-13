"""Recompute E1.6 baseline semantics without changing the original run."""
import csv
import hashlib
import json
import math
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from run import observed_collision, sampled_point_collision
from wms.trajectory import predict

SOURCE = ROOT / "outputs/E1_6_trajectory_verification/run_20261212_111839_874205"
STARTS = {
    "wall_forward": ([1, 0, 0.85], 0),
    "wall_detour": ([1, 2.5, 0.85], 0),
    "thin_fast": ([8.5, -3, 0.85], 0),
    "thin_small_agent": ([8.5, -3, 0.85], 0),
    "wall_edge_graze": ([1, 1.85, 0.85], 0),
    "wall_edge_clear": ([1, 2.05, 0.85], 0),
    "turn_left": ([1, 0, 0.85], 0),
    "turn_right": ([1, 0, 0.85], 0),
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sparse_points(first, last, spacing):
    first, last = np.asarray(first, float), np.asarray(last, float)
    count = max(2, math.ceil(float(np.linalg.norm(last - first)) / spacing) + 1)
    return np.linspace(first, last, count).tolist()


def confusion(rows, field):
    truth = [r["pybullet_reference"] for r in rows]
    predicted = [r[field] for r in rows]
    return {"TP": sum(y == 1 and p == 1 for y, p in zip(truth, predicted)),
            "TN": sum(y == 0 and p == 0 for y, p in zip(truth, predicted)),
            "FP": sum(y == 0 and p == 1 for y, p in zip(truth, predicted)),
            "FN": sum(y == 1 and p == 0 for y, p in zip(truth, predicted))}


def main():
    original_results = SOURCE / "results.csv"
    original_metrics = SOURCE / "metrics.json"
    hashes_before = {"results.csv": sha(original_results), "metrics.json": sha(original_metrics)}
    original = list(csv.DictReader(original_results.open(newline="", encoding="utf-8")))
    envelopes = json.loads((SOURCE / "visualizations/observed_envelopes.json").read_text())
    if [r["case"] for r in original] != list(STARTS):
        raise RuntimeError("Source case list changed; audit requires explicit review")
    rows, traces = [], {}
    for record in original:
        name = record["case"]
        start, heading = STARTS[name]
        radius = float(record["radius_m"])
        trajectory = predict(start, heading, float(record["speed_mps"]),
                             float(record["yaw_rate_rps"]), float(record["duration_s"]))
        endpoint_samples = [trajectory[-1], trajectory[-1]]
        sparse = sparse_points(trajectory[0], trajectory[-1], 1.0)
        recomputed = {
            "endpoint_only_collision": int(sampled_point_collision(endpoint_samples, radius, envelopes, 1.0)),
            "sparse_1m_collision": int(sampled_point_collision([trajectory[0], trajectory[-1]], radius, envelopes, 1.0)),
            "segment_wise_collision": int(observed_collision(trajectory, radius, envelopes)),
        }
        expected = {"endpoint_only_collision": int(record["endpoint_only_collision"]),
                    "sparse_1m_collision": int(record["sparse_1m_collision"]),
                    "segment_wise_collision": int(record["predicted_collision"])}
        if recomputed != expected:
            raise RuntimeError(f"Recomputed fields differ for {name}: {recomputed} vs {expected}")
        row = {"case": name, "pybullet_reference": int(record["bullet_reference_collision"]),
               "clearance_m": float(record["reference_min_clearance_m"]),
               **recomputed}
        rows.append(row)
        if name in ("wall_forward", "thin_fast", "thin_small_agent"):
            traces[name] = {"agent_radius_m": radius, "predicted_waypoints_xyz": trajectory,
                            "endpoint_only_samples_xyz": endpoint_samples,
                            "sparse_1m_samples_xyz": sparse,
                            "segment_wise_edges": [[a, b] for a, b in zip(trajectory[:-1], trajectory[1:])],
                            "reference_clearance_m": row["clearance_m"],
                            "decisions": recomputed}
    counts = {method: confusion(rows, method) for method in
              ("endpoint_only_collision", "sparse_1m_collision", "segment_wise_collision")}
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    branch = subprocess.check_output(["git", "branch", "--show-current"], cwd=ROOT, text=True).strip()
    dirty = bool(subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=normal"],
                                         cwd=ROOT, text=True).strip())
    stamp = datetime.now(timezone.utc).strftime("audit_%Y%m%d_%H%M%S_%f")
    out = ROOT / "outputs/E1_6_trajectory_verification" / stamp
    out.mkdir(parents=True, exist_ok=False)
    with (out / "comparison.csv").open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    (out / "sample_positions.json").write_text(json.dumps(traces, indent=2) + "\n")
    original_environment = json.loads((SOURCE / "environment_report.json").read_text())
    metrics = {"source_run": str(SOURCE.relative_to(ROOT)), "original_sha256": hashes_before,
               "source_run_git_commit": original_environment["git_commit"],
               "audit_script_sha256": sha(Path(__file__)), "git_commit": commit,
               "git_branch": branch, "git_dirty": dirty,
               "generated_utc": datetime.now(timezone.utc).isoformat(), "counts": counts,
               "wall_edge_graze": {"reference_clearance_m": next(r["clearance_m"] for r in rows if r["case"] == "wall_edge_graze"),
                                   "reference_penetration_rule": "clearance < -0.001 m",
                                   "physical_category": "CONTACT"}}
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    labels = ["PyBullet reference", "Endpoint only", "1 m sparse", "Segment-wise"]
    values = np.array([[r["pybullet_reference"] for r in rows],
                       [r["endpoint_only_collision"] for r in rows],
                       [r["sparse_1m_collision"] for r in rows],
                       [r["segment_wise_collision"] for r in rows]])
    fig, ax = plt.subplots(figsize=(10, 3.8))
    ax.imshow(values, cmap="RdYlGn_r", vmin=0, vmax=1, aspect="auto")
    ax.set(xticks=np.arange(len(rows)), xticklabels=[r["case"] for r in rows],
           yticks=np.arange(4), yticklabels=labels,
           title="E1.6 audit: 1 means envelope hit or reference penetration")
    ax.tick_params(axis="x", rotation=35)
    for i in range(4):
        for j in range(len(rows)):
            ax.text(j, i, str(values[i, j]), ha="center", va="center", color="black")
    fig.tight_layout()
    fig.savefig(out / "comparison.png", dpi=150)
    plt.close(fig)
    table = "| Method | TP | TN | FP | FN |\n|---|---:|---:|---:|---:|\n"
    for label, key in zip(labels[1:], counts):
        c = counts[key]
        table += f"| {label} | {c['TP']} | {c['TN']} | {c['FP']} | {c['FN']} |\n"
    lines = ["# E1.6 Baseline Field Audit", "", "## Source and preservation", "",
             f"Original run: `{SOURCE.relative_to(ROOT)}`. This audit wrote only to `{out.relative_to(ROOT)}`.",
             f"Original results.csv SHA-256: `{hashes_before['results.csv']}`.",
             f"Original metrics.json SHA-256: `{hashes_before['metrics.json']}`.", "",
             "## Field definitions", "",
             "- `bullet_reference_collision = 1` means PyBullet minimum signed clearance is strictly below -0.001 m. `0` includes FREE and CONTACT. This is a dense 0.005 m query reference, not exact continuous collision detection.",
             "- `endpoint_only_collision = 1` means the final predicted center position overlaps an agent-radius-expanded observed surface envelope. The implementation passes the endpoint twice, so both samples are identical. `0` means this single position did not overlap; it says nothing about the preceding path.",
             "- `sparse_1m_collision = 1` means at least one discrete center position on the straight chord from first to last predicted pose overlaps an expanded observed envelope. `0` means none of those positions overlapped. The chord discards curvature for turn actions.",
             "- `segment_wise_collision = 1` means at least one complete segment of the predicted polyline intersects an expanded observed envelope. `0` means no such segment-envelope intersection was found. The envelope is observation-derived and approximate.", "",
             "## Recomputed comparison against PyBullet reference", "", table,
             "All recomputed binary fields match the saved CSV values. The per-case comparison is in `comparison.csv` and `comparison.png`.", "",
             "## Collision-case sample traces", "",
             "- `wall_forward` predicted centers are x=1.0, 1.2, ..., 5.0 m at y=0. Endpoint-only checks x=5.0. The 1 m baseline checks x=1, 2, 3, 4, 5. Segment-wise checks all 20 adjacent 0.2 m edges. Results are 0, 1, 1 against PyBullet 1.",
             "- `thin_fast` predicted centers are x=8.5, 9.0, 9.5 m at y=-3. Endpoint-only checks x=9.5. The 1 m baseline checks x=8.5 and 9.5. Segment-wise checks [8.5,9.0] and [9.0,9.5]. Results are 0, 0, 1 against PyBullet 1.",
             "- `thin_small_agent` uses the same center positions as `thin_fast` with radius 0.1 m. Results are again 0, 0, 1 against PyBullet 1. Exact coordinates and edges are in `sample_positions.json`.", "",
             "## Wall-edge graze and corrected interpretation", "",
             "`wall_edge_graze` has PyBullet minimum clearance -2.220446049250313e-16 m, numerically zero. The experiment defines penetration only for clearance < -0.001 m, so the binary reference is 0. Physically this is CONTACT, not free clearance. All three observation-derived methods also return 0, but those binary values do not establish that they recognized contact. The observed wall envelope reaches y=1.58816 m; after 0.25 m inflation it reaches y=1.83816 m, below the test center y=1.85 m. This illustrates an observation-envelope edge error of about 0.01184 m.",
             "", "The original aggregate TP=3, TN=5, FP=0, FN=0 applies only to segment-wise verification. Endpoint-only misses all three reference penetrations. The 1 m sparse method detects the normal wall and misses both thin-wall penetrations. The eight fixed cases are too few for a general safety claim. No original result was altered."]
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    if {name: sha(SOURCE / name) for name in hashes_before} != hashes_before:
        raise RuntimeError("Original source files changed during audit")
    print(out)
    print(json.dumps(counts, indent=2))


if __name__ == "__main__":
    main()

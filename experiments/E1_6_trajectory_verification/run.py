"""E1.6: candidate trajectory safety from observed RGB-D surface envelopes."""
import sys
import time
import traceback
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pybullet as p

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from wms.camera import backproject, capture, color_labels
from wms.geometry import segment_aabb_hit, select_sphere
from wms.record import finish_run, save_json, start_run
from wms.scene import Scene
from wms.trajectory import predict


def observed_envelopes(scene, radius_m):
    envelopes = {}
    for eye, target in [([1, 0, 1.4], [5, 0, 1.4]), ([7, -3, 1.4], [11, -3, 1.4])]:
        cloud = backproject(capture(scene.client, eye, target), stride=2)
        selected = select_sphere(cloud["points"], eye, radius_m)
        labels = color_labels(cloud["colors"])
        for name in ("wall", "thin_wall"):
            points = cloud["points"][(labels == name) & selected]
            if len(points):
                envelopes[name] = {"lower": points.min(axis=0).tolist(),
                                   "upper": points.max(axis=0).tolist(),
                                   "observed_points": len(points)}
    return envelopes


def observed_collision(path, radius, envelopes):
    """Continuous segment-AABB test on observed surface envelopes, not GT AABBs."""
    for envelope in envelopes.values():
        lower, upper = np.asarray(envelope["lower"]), np.asarray(envelope["upper"])
        if upper[2] < path[0][2] - (0.6 + radius) or lower[2] > path[0][2] + (0.6 + radius):
            continue
        lo, hi = lower[:2] - radius, upper[:2] + radius
        if any(segment_aabb_hit(a[:2], b[:2], lo, hi) for a, b in zip(path[:-1], path[1:])):
            return True
    return False


def sampled_point_collision(path, radius, envelopes, step):
    """Discrete center samples with volume inflation, used only as a baseline."""
    for a, b in zip(path[:-1], path[1:]):
        a, b = np.asarray(a), np.asarray(b)
        count = max(2, int(np.ceil(np.linalg.norm(b - a) / step)) + 1)
        for point in np.linspace(a, b, count):
            for envelope in envelopes.values():
                lower, upper = np.asarray(envelope["lower"]), np.asarray(envelope["upper"])
                if lower[2] <= point[2] + 0.6 + radius and upper[2] >= point[2] - 0.6 - radius:
                    if np.all(point[:2] >= lower[:2] - radius) and np.all(point[:2] <= upper[:2] + radius):
                        return True
    return False


def bullet_reference(scene, path, radius):
    """Dense independent PyBullet query reference, not mathematically exact CCD."""
    shape = p.createCollisionShape(p.GEOM_CAPSULE, radius=radius, height=1.2, physicsClientId=scene.client)
    agent = p.createMultiBody(baseMass=0, baseCollisionShapeIndex=shape,
                              basePosition=path[0], physicsClientId=scene.client)
    distances = []
    try:
        for a, b in zip(path[:-1], path[1:]):
            a, b = np.asarray(a), np.asarray(b)
            n = max(2, int(np.ceil(np.linalg.norm(b - a) / 0.005)) + 1)
            for position in np.linspace(a, b, n):
                p.resetBasePositionAndOrientation(agent, position, [0, 0, 0, 1], physicsClientId=scene.client)
                for name in ("wall", "thin_wall"):
                    matches = p.getClosestPoints(agent, scene.bodies[name], distance=20, physicsClientId=scene.client)
                    distances.extend(float(hit[8]) for hit in matches)
        return min(distances) < -0.001, min(distances)
    finally:
        p.removeBody(agent, physicsClientId=scene.client)


def experiment(path, config):
    scene = Scene()
    try:
        envelopes = observed_envelopes(scene, config["memory_radius_m"])
        save_json(path / "visualizations" / "observed_envelopes.json", envelopes)
        cases = [
            ("wall_forward", [1, 0, 0.85], 0, 4, 0, 1, 0.25),
            ("wall_detour", [1, 2.5, 0.85], 0, 4, 0, 1, 0.25),
            ("thin_fast", [8.5, -3, 0.85], 0, 10, 0, 0.1, 0.25),
            ("thin_small_agent", [8.5, -3, 0.85], 0, 10, 0, 0.1, 0.1),
            ("wall_edge_graze", [1, 1.85, 0.85], 0, 4, 0, 1, 0.25),
            ("wall_edge_clear", [1, 2.05, 0.85], 0, 4, 0, 1, 0.25),
            ("turn_left", [1, 0, 0.85], 0, 2, 1.57, 1, 0.25),
            ("turn_right", [1, 0, 0.85], 0, 2, -1.57, 1, 0.25),
        ]
        rows, paths = [], {}
        for name, start, heading, speed, yaw, duration, radius in cases:
            trajectory = predict(start, heading, speed, yaw, duration)
            paths[name] = trajectory
            t0 = time.perf_counter()
            predicted = observed_collision(trajectory, radius, envelopes)
            latency = (time.perf_counter() - t0) * 1000
            gt, min_clearance = bullet_reference(scene, trajectory, radius)
            endpoint_only = sampled_point_collision([trajectory[-1], trajectory[-1]], radius, envelopes, 1)
            sparse = sampled_point_collision([trajectory[0], trajectory[-1]], radius, envelopes, 1)
            rows.append({"case": name, "radius_m": radius, "speed_mps": speed,
                         "yaw_rate_rps": yaw, "duration_s": duration,
                         "predicted_collision": int(predicted), "bullet_reference_collision": int(gt),
                         "reference_min_clearance_m": min_clearance,
                         "endpoint_only_collision": int(endpoint_only),
                         "sparse_1m_collision": int(sparse),
                         "verification_latency_ms": latency})
        y = np.asarray([r["bullet_reference_collision"] for r in rows], dtype=int)
        pred = np.asarray([r["predicted_collision"] for r in rows], dtype=int)
        tp = int(np.sum((y == 1) & (pred == 1)))
        tn = int(np.sum((y == 0) & (pred == 0)))
        fp = int(np.sum((y == 0) & (pred == 1)))
        fn = int(np.sum((y == 1) & (pred == 0)))
        thin_path = paths["thin_fast"]
        sensitivity = {str(step): int(sampled_point_collision([thin_path[0], thin_path[-1]],
                                                          0.25, envelopes, step))
                       for step in [0.02, 0.1, 0.5, 1.0]}
        metrics = {"tp": tp, "tn": tn, "fp": fp, "fn": fn, "accuracy": (tp + tn) / len(rows),
                   "recall": tp / (tp + fn) if tp + fn else None,
                   "false_safe_rate": fn / (tp + fn) if tp + fn else None,
                   "false_positive_rate": fp / (fp + tn) if fp + tn else None,
                   "verification_latency_ms_median": float(np.median([r["verification_latency_ms"] for r in rows])),
                   "trajectory_prediction_error_m": None,
                   "trajectory_prediction_error_reason": "No independent executed-motion trajectory in this kinematic experiment",
                   "reference_spacing_m": 0.005,
                   "thin_wall_discrete_sampling": sensitivity,
                   "envelope_labels": list(envelopes)}
        checks = {"observed_wall": "wall" in envelopes,
                  "observed_thin_wall": "thin_wall" in envelopes,
                  "normal_wall_detected": bool(rows[0]["predicted_collision"]),
                  "thin_fast_detected": bool(rows[2]["predicted_collision"]),
                  "thin_1m_baseline_missed": sensitivity["1.0"] == 0,
                  "clear_path_accepted": not bool(rows[1]["predicted_collision"])}
        metrics["checks"] = checks
        fig, ax = plt.subplots(figsize=(8, 4))
        x = np.arange(len(rows))
        ax.bar(x - 0.2, y, 0.4, label="PyBullet reference")
        ax.bar(x + 0.2, pred, 0.4, label="Observed-envelope verification")
        ax.set(xticks=x, xticklabels=[r["case"] for r in rows], ylabel="Collision (1=yes)", ylim=(0, 1.25))
        ax.tick_params(axis="x", rotation=45)
        ax.legend()
        fig.tight_layout()
        fig.savefig(path / "visualizations" / "case_predictions.png", dpi=130)
        plt.close(fig)
        return rows, metrics, checks
    finally:
        scene.close()


def main():
    config = {"seed": 0, "scene_version": "controlled E1 geometry", "camera_size": [320, 240],
              "observation_pixel_stride": 2, "reference_spacing_m": 0.005,
              "candidate_model": "constant planar speed and yaw rate", "trajectory_dt_s": 0.05,
              "agent_capsule_cylinder_height_m": 1.2, "memory_radius_m": 4.0}
    path, env = start_run("E1_6_trajectory_verification", config, __file__)
    rows, metrics, failure = [], {}, None
    try:
        rows, metrics, checks = experiment(path, config)
        if not all(checks.values()):
            failure = "Failed required checks: " + ", ".join(k for k, v in checks.items() if not v)
    except Exception:
        failure = traceback.format_exc()
    report = f"""# E1.6 Candidate Action Trajectory Verification

## Purpose

Predict candidate Forward and Turn trajectories, then test the entire path against surface envelopes derived from actual RGB-D frames. The verifier never receives PyBullet obstacle AABBs. PyBullet dense geometric queries provide an independent reference.

## Inputs and method

Eight candidate actions cover normal wall, detour, 0.04 m thin wall at 10 m/s, two capsule radii, wall edge, and turns. Observed RGB-D surface points are selected inside a 4 m camera-centered sphere before forming obstacle envelopes. A constant-speed/yaw-rate kinematic model generates predicted paths. Every piecewise segment is intersected continuously with an agent-radius-inflated 2D envelope of observed surfaces. This protects against spacing gaps within the observed-envelope approximation. It is conservative and can produce false positives. The PyBullet reference samples at 0.005 m and is not exact continuous collision detection.

## Actual results

Status: {'FAIL' if failure else 'PASS'}. TP={metrics.get('tp', 'NA')}, TN={metrics.get('tn', 'NA')}, FP={metrics.get('fp', 'NA')}, FN={metrics.get('fn', 'NA')}. Accuracy={metrics.get('accuracy', 'NA')}; recall={metrics.get('recall', 'NA')}; false-safe={metrics.get('false_safe_rate', 'NA')}; false-positive={metrics.get('false_positive_rate', 'NA')}. Median verification latency={metrics.get('verification_latency_ms_median', 'NA')} ms. Per-case results are in results.csv and visualizations/case_predictions.png.

Thin-wall discrete sampling baseline (collision=1): {metrics.get('thin_wall_discrete_sampling', 'NA')}. Endpoint-only and 1 m sparse baselines are recorded per case in results.csv.

## Failures and limits

{failure or 'No required check failed.'} This is a small deterministic test set. Surface envelope bounds are inferred from color-marked visible surfaces, so occlusion, discretization, and unknown backsides limit validity. Agent vertical extent is handled as an interval test. Trajectory prediction error is unmeasured because no independent executed-motion trace exists. Results do not establish real-world or learned-world-model safety.
"""
    finish_run(path, env, rows, metrics, report, failure)
    print(path)
    return 1 if failure else 0


if __name__ == "__main__":
    sys.exit(main())

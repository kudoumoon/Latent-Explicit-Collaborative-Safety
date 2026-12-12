"""E2 matched observation replay across three memory policies."""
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
from wms.geometry import segment_aabb_hit
from wms.memory import SpatialMemory
from wms.record import finish_run, save_json, start_run
from wms.scene import Scene

POLICIES = ["full_eviction", "full_retention", "lightweight_archive"]


def observe(scene, eye, target, label):
    cloud = backproject(capture(scene.client, eye, target), stride=2)
    labels = color_labels(cloud["colors"])
    points = cloud["points"][labels == label]
    return {label: points} if len(points) else {}


def predicts_collision(envelopes, path, radius=0.25):
    for item in envelopes.values():
        lo, hi = np.asarray(item["lower"]), np.asarray(item["upper"])
        if hi[2] < path[0][2] - 0.85 or lo[2] > path[0][2] + 0.85:
            continue
        for a, b in zip(path[:-1], path[1:]):
            if segment_aabb_hit(a[:2], b[:2], lo[:2] - radius, hi[:2] + radius):
                return True
    return False


def bullet_truth(scene, path, obstacle):
    if obstacle not in scene.bodies:
        return False
    shape = p.createCollisionShape(p.GEOM_CAPSULE, radius=0.25, height=1.2, physicsClientId=scene.client)
    agent = p.createMultiBody(baseMass=0, baseCollisionShapeIndex=shape, basePosition=path[0],
                              physicsClientId=scene.client)
    try:
        for a, b in zip(path[:-1], path[1:]):
            a, b = np.asarray(a), np.asarray(b)
            count = max(2, int(np.ceil(np.linalg.norm(b - a) / 0.005)) + 1)
            for point in np.linspace(a, b, count):
                p.resetBasePositionAndOrientation(agent, point, [0, 0, 0, 1], physicsClientId=scene.client)
                if any(hit[8] < -0.001 for hit in p.getClosestPoints(
                        agent, scene.bodies[obstacle], distance=2, physicsClientId=scene.client)):
                    return True
        return False
    finally:
        p.removeBody(agent, physicsClientId=scene.client)


def scenario(name, radius):
    scene = Scene()
    if name.startswith("wall"):
        label = "wall"
        home, target = [1, 0, 1.4], [5, 0, 1.4]
        path = [[1, 0, 0.85], [5, 0, 0.85]]
    else:
        label = "block"
        home, target = [6, 2, 1.4], [10, 2, 1.4]
        path = [[7, 2, 0.85], [9, 2, 0.85]]
    away, away_target = [11, -3, 1.4], [15, -3, 1.4]
    snapshots = [(home, observe(scene, home, target, label))]
    snapshots.append((away, observe(scene, away, away_target, label)))
    if name == "block_moved":
        scene.move("block", [8, 3, 0.5])
    if name == "block_deleted":
        scene.remove("block")
    snapshots.append((home, observe(scene, home, target, label)))
    if name == "wall_repeat":
        snapshots.extend([(away, observe(scene, away, away_target, label)),
                          (home, observe(scene, home, target, label))])
    truth = bullet_truth(scene, path, label)
    gt_aabb = p.getAABB(scene.bodies[label], physicsClientId=scene.client) if label in scene.bodies else None
    scene.close()
    return snapshots, path, truth, label, gt_aabb


def scenario_rows(name, config):
    snapshots, path, truth, label, gt_aabb = scenario(name, config["radius_m"])
    rows = []
    for policy in POLICIES:
        memory = SpatialMemory(policy, config["radius_m"])
        events = [memory.update(eye, observation, tick) for tick, (eye, observation) in enumerate(snapshots)]
        envelopes = memory.active_envelopes(snapshots[-1][0])
        t0 = time.perf_counter()
        predicted = predicts_collision(envelopes, path)
        verify_ms = (time.perf_counter() - t0) * 1000
        geometry_error = None
        if label in envelopes and gt_aabb is not None:
            geometry_error = float(np.linalg.norm(
                (np.asarray(envelopes[label]["lower"]) + np.asarray(envelopes[label]["upper"])) / 2
                - (np.asarray(gt_aabb[0]) + np.asarray(gt_aabb[1])) / 2))
        rows.append({"scenario": name, "policy": policy, "truth_collision": int(truth),
                     "predicted_collision": int(predicted), "false_safe": int(truth and not predicted),
                     "false_positive": int(not truth and predicted),
                     "memory_bytes_after_leave": events[1]["memory_bytes"],
                     "memory_bytes_after_revisit": events[-1]["memory_bytes"],
                     "dense_after_leave": events[1]["dense_objects"],
                     "archived_after_leave": events[1]["archived_objects"],
                     "relocalized_at_revisit": int(events[-1]["matches"] > 0),
                     "geometry_center_error_m": geometry_error,
                     "update_latency_ms_total": sum(e["update_ms"] for e in events),
                     "retrieval_latency_ms_total": sum(e["retrieval_ms"] for e in events),
                     "verification_latency_ms": verify_ms,
                     "counterfactual_collision_if_accepted": int(truth and not predicted),
                     "closed_loop_collision": None})
    return rows, {"scenario": name, "observation_counts":
                  [{key: len(value) for key, value in obs.items()} for _, obs in snapshots],
                  "truth_collision": truth}


def growth_rows(config):
    # Unique observable color markers arrive sequentially. Shared replay for all policies.
    scene = Scene()
    for existing in ("ground", "wall", "block", "thin_wall"):
        scene.remove(existing)
    palette = [(0.9, 0.1, 0.1), (0.1, 0.9, 0.1), (0.1, 0.1, 0.9),
               (0.9, 0.9, 0.1), (0.9, 0.1, 0.9), (0.1, 0.9, 0.9)]
    snapshots = []
    try:
        for index, color in enumerate(palette):
            x = 1.5 + index * 1.5
            name = f"marker_{index}"
            scene.add_box(name, [0.3, 0.3, 0.6], [x, -3, 0.3], [*color, 1])
            eye, target = [x - 1, -3, 0.6], [x + 1, -3, 0.6]
            cloud = backproject(capture(scene.client, eye, target), stride=2)
            # Color ratio identifies the known colored marker from rendered RGB only.
            rgb = cloud["colors"].astype(float)
            norm = rgb / np.maximum(rgb.max(axis=1, keepdims=True), 1)
            reference = np.asarray(color) / max(color)
            matching = np.max(np.abs(norm - reference), axis=1) < 0.25
            points = cloud["points"][matching]
            snapshots.append((eye, {name: points} if len(points) else {}))
            scene.remove(name)
    finally:
        scene.close()
    rows = []
    for policy in POLICIES:
        memory = SpatialMemory(policy, config["radius_m"])
        for index, (eye, observation) in enumerate(snapshots):
            event = memory.update(eye, observation, index)
            rows.append({"scenario": "growth", "policy": policy, "step": index,
                         "observed_marker": int(bool(observation)), "memory_bytes": event["memory_bytes"],
                         "dense_objects": event["dense_objects"],
                         "archived_objects": event["archived_objects"]})
    return rows


def main():
    config = {"seed": 0, "radius_m": 4.0, "camera_size": [320, 240],
              "pixel_stride": 2, "reference_spacing_m": 0.005,
              "strategies": POLICIES, "scene_version": "controlled E1 geometry"}
    path, env = start_run("E2_spatial_memory", config, __file__)
    rows, metrics, failure = [], {}, None
    try:
        scenario_names = ["wall_return", "block_return", "block_moved", "block_deleted", "wall_repeat"]
        details = []
        for name in scenario_names:
            current, detail = scenario_rows(name, config)
            rows.extend(current)
            details.append(detail)
        growth = growth_rows(config)
        save_json(path / "visualizations" / "growth_results.json", growth)
        save_json(path / "visualizations" / "observation_counts.json", details)
        summary = {}
        for policy in POLICIES:
            subset = [r for r in rows if r["policy"] == policy]
            positives = sum(r["truth_collision"] for r in subset)
            negatives = len(subset) - positives
            summary[policy] = {"false_safe_rate": sum(r["false_safe"] for r in subset) / positives if positives else None,
                               "false_positive_rate": sum(r["false_positive"] for r in subset) / negatives if negatives else None,
                               "closed_loop_collision_rate": None,
                               "counterfactual_unsafe_acceptance_rate": sum(r["counterfactual_collision_if_accepted"] for r in subset) / len(subset),
                               "relocalization_rate": sum(r["relocalized_at_revisit"] for r in subset) / len(subset),
                               "memory_after_leave_bytes_mean": float(np.mean([r["memory_bytes_after_leave"] for r in subset])),
                               "update_latency_ms_mean": float(np.mean([r["update_latency_ms_total"] for r in subset])),
                               "retrieval_latency_ms_mean": float(np.mean([r["retrieval_latency_ms_total"] for r in subset])),
                               "geometry_center_error_m_mean": float(np.mean([r["geometry_center_error_m"] for r in subset if r["geometry_center_error_m"] is not None]))}
        metrics = {"summary": summary, "scenario_count": len(scenario_names),
                   "growth_steps": len(growth) // len(POLICIES),
                   "growth_final_bytes": {policy: next(r["memory_bytes"] for r in reversed(growth) if r["policy"] == policy)
                                          for policy in POLICIES}}
        checks = {"all_scenarios_matched": len(rows) == len(scenario_names) * 3,
                  "delete_ground_truth_safe": all(r["truth_collision"] == 0 for r in rows if r["scenario"] == "block_deleted"),
                  "archive_not_used_as_live_geometry": all(r["predicted_collision"] == 0 for r in rows if r["scenario"] == "block_deleted" and r["policy"] == "lightweight_archive"),
                  "growth_observed_six_markers": all(r["observed_marker"] for r in growth),
                  "retention_keeps_more_on_leave": summary["full_retention"]["memory_after_leave_bytes_mean"] > summary["full_eviction"]["memory_after_leave_bytes_mean"]}
        metrics["checks"] = checks
        if not all(checks.values()):
            failure = "Failed checks: " + ", ".join(k for k, v in checks.items() if not v)
        fig, ax = plt.subplots(figsize=(7, 4))
        for policy in POLICIES:
            seq = [r for r in growth if r["policy"] == policy]
            ax.plot([r["step"] for r in seq], [r["memory_bytes"] for r in seq], marker="o", label=policy)
        ax.set(xlabel="Sequential observed marker", ylabel="Stored payload bytes", title="Memory growth under matched observations")
        ax.legend()
        fig.tight_layout()
        fig.savefig(path / "visualizations" / "memory_growth.png", dpi=130)
        plt.close(fig)
    except Exception:
        failure = traceback.format_exc()
    report = f"""# E2 Spatial Memory Retention and Efficiency

## Purpose and matched design

Compare full eviction, full retention, and lightweight archive on identical replayed RGB-D observations. Controlled color markers provide object association. Five revisit scenarios include static wall, static block, moved block, deleted block, and repeated wall revisit. A separate six-marker sequence tests growth. Radius R=4 m. The independent PyBullet dense query labels candidate path collision.

## Actual results

Status: {'FAIL' if failure else 'PASS'}. Summary: {metrics.get('summary', 'unavailable')}. Per-scenario rows are in results.csv. Memory growth is in visualizations/growth_results.json and memory_growth.png. Payload byte estimates exclude Python container overhead. Latencies are CPU wall-clock measurements from one run.

## Failure cases and limitations

{failure or 'No required automated check failed.'} Full retention can keep stale geometry after an object is deleted, creating a false positive. Lightweight archive keeps only metadata when the object is outside the active radius and does not treat it as current geometry. Revisit observation is required for reactivation. Color marker association, limited viewpoints, and five deterministic scenarios do not establish general re-identification, occlusion handling, or real-world safety. A deleted object hidden by an occluder could not be distinguished from one absent from the scene by this mechanism. Closed-loop collision here is a counterfactual unsafe-action acceptance indicator; no physical closed-loop rollout was executed.
"""
    finish_run(path, env, rows, metrics, report, failure)
    print(path)
    return 1 if failure else 0


if __name__ == "__main__":
    sys.exit(main())

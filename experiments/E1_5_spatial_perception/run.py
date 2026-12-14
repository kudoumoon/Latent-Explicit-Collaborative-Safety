"""E1.5: RGB-D surface reconstruction and camera-centered selection."""
import json
import sys
import time
import traceback
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pybullet as p

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from wms.camera import backproject, capture, color_labels
from wms.geometry import select_axial, select_sphere
from wms.record import finish_run, save_json, start_run
from wms.scene import Scene


def experiment(path, config):
    scene = Scene()
    rows, checks = [], {}
    try:
        poses = [([1, 0, 1.4], [5, 0, 1.4]),
                 ([1, 1, 1.4], [4, 0, 1.4]),
                 ([10, 0, 1.4], [14, 0, 1.4])]
        history = np.empty((0, 3))
        prior_active = np.empty(0, dtype=bool)
        memory_events = []
        wall_x = []
        for index, (eye, target) in enumerate(poses):
            frame = capture(scene.client, eye, target, width=config["width"],
                            height=config["height"])
            cv2.imwrite(str(path / "visualizations" / f"rgb_{index}.png"),
                        cv2.cvtColor(frame["rgb"], cv2.COLOR_RGB2BGR))
            cloud = backproject(frame, config["pixel_stride"])
            points, pixels = cloud["points"], cloud["pixels"]
            labels = color_labels(cloud["colors"])
            if index < 2:
                wall_points = points[labels == "wall"]
                wall_x.append(float(np.median(wall_points[:, 0])) if len(wall_points) else None)
            if index == 2:
                checks["wall_not_observed_when_looking_away"] = int(np.sum(labels == "wall")) == 0
            # Independent PyBullet ray oracle on a fixed subset of sampled pixels.
            selected = np.arange(0, len(points), max(1, len(points) // 400))
            direction = points[selected] - np.asarray(eye)
            endpoints = np.asarray(eye) + direction * 1.05
            hits = p.rayTestBatch([eye] * len(selected), endpoints.tolist(), physicsClientId=scene.client)
            errors = [np.linalg.norm(points[selected[i]] - np.asarray(hit[3]))
                      for i, hit in enumerate(hits) if hit[0] >= 0]
            median_error = float(np.median(errors)) if errors else None
            p95_error = float(np.percentile(errors, 95)) if errors else None
            checks[f"ray_geometry_{index}"] = (median_error < 0.03 if errors else len(points) == 0)
            for radius in config["radii_m"]:
                start = time.perf_counter()
                sphere = select_sphere(points, eye, radius)
                axial = select_axial(cloud["axial_depth"], radius)
                latency = (time.perf_counter() - start) * 1000
                dist = np.linalg.norm(points - np.asarray(eye), axis=1)
                # Independent from the selection implementation; same observation, distinct formula.
                expected = dist <= radius
                checks[f"sphere_selection_{index}_{radius}"] = bool(np.array_equal(sphere, expected))
                if index == 0 and radius == 4:
                    np.save(path / "visualizations" / "world_points_observed.npy", points)
                rows.append({"frame": index, "radius_m": radius, "observed_points": len(points),
                             "sphere_points": int(sphere.sum()), "axial_points": int(axial.sum()),
                             "axial_extra_points": int(np.sum(axial & ~sphere)),
                             "selection_accuracy": float(np.mean(sphere == expected)) if len(points) else None,
                             "ray_median_error_m": median_error, "ray_p95_error_m": p95_error,
                             "independent_ray_hit_count": len(errors),
                             "independent_ray_sample_count": len(selected),
                             "visible_ray_hit_rate": len(errors) / len(selected) if len(selected) else None,
                             "update_latency_ms": latency})
            before = history.copy()
            history = np.concatenate([history, points], axis=0)
            active = select_sphere(history, eye, 4.0)
            evicted = int(np.sum(prior_active & ~active[:len(before)]))
            added = int(np.sum(active[len(before):]))
            memory_events.append({"frame": index, "camera": eye, "added": added,
                                  "evicted": evicted, "active": int(active.sum()),
                                  "historical_total": len(history)})
            prior_active = active
            # Historical coordinates remain immutable; only active membership moves.
            checks[f"history_coordinate_stability_{index}"] = bool(
                np.array_equal(history[:len(before)], before))
            save_json(path / "visualizations" / f"frame_{index}_camera.json",
                      {"eye": eye, "target": target, "K": frame["K"].tolist(),
                       "camera_to_world": frame["camera_to_world"].tolist(),
                       "observed_points": len(points), "label_counts":
                       {name: int(np.sum(labels == name)) for name in ("wall", "block", "thin_wall")}})
        checks["wall_world_alignment"] = all(v is not None for v in wall_x) and abs(wall_x[0] - wall_x[1]) < 0.03
        checks["wall_gt_independent"] = all(v is not None and abs(v - 3.85) < 0.03 for v in wall_x)
        checks["memory_eviction_on_camera_move"] = memory_events[-1]["evicted"] > 0
        save_json(path / "visualizations" / "memory_events.json", memory_events)
        # A camera-axis threshold is not an Euclidean camera-centered sphere.
        checks["axial_sphere_disagree"] = any(row["axial_extra_points"] > 0 for row in rows)
        fig, ax = plt.subplots(figsize=(6, 4))
        for radius in config["radii_m"]:
            subset = [r for r in rows if r["radius_m"] == radius]
            ax.plot([r["frame"] for r in subset], [r["sphere_points"] for r in subset], marker="o", label=f"R={radius} m")
        ax.set(xlabel="Camera observation index", ylabel="Active observed surface points", title="Camera-centered selection")
        ax.legend()
        fig.tight_layout()
        fig.savefig(path / "visualizations" / "selection.png", dpi=130)
        plt.close(fig)
        metrics = {"checks_passed": sum(checks.values()), "checks_total": len(checks),
                   "ray_median_error_max_m": max(r["ray_median_error_m"] for r in rows if r["ray_median_error_m"] is not None),
                   "ray_p95_error_max_m": max(r["ray_p95_error_m"] for r in rows if r["ray_p95_error_m"] is not None),
                   "wall_x_median_by_front_view": wall_x,
                   "history_point_count": len(history), "checks": checks}
        metrics["visible_ray_hit_rate_min"] = min(r["visible_ray_hit_rate"] for r in rows
                                                  if r["visible_ray_hit_rate"] is not None)
        metrics["memory_events"] = memory_events
        return rows, metrics
    finally:
        scene.close()


def main():
    config = {"seed": 0, "width": 320, "height": 240, "pixel_stride": 4,
              "radii_m": [2.0, 4.0, 8.0], "camera_fov_deg": 70,
              "scene_version": "controlled static PyBullet E1 geometry"}
    path, env = start_run("E1_5_spatial_perception", config, __file__)
    rows, metrics, failure = [], {}, None
    try:
        rows, metrics = experiment(path, config)
        if not all(metrics["checks"].values()):
            failure = "Failed checks: " + ", ".join(k for k, v in metrics["checks"].items() if not v)
    except Exception:
        failure = traceback.format_exc()
    report = f"""# E1.5 Camera-centered Spatial Perception

+## Purpose and hypothesis
+
+Test RGB-D backprojection, world alignment, view visibility, and Euclidean camera-centered selection. Depth is axial while sphere radius uses Euclidean camera distance.
+
+## Inputs and method
+
+Three actual PyBullet camera observations, including a rotated view looking away from the wall. 320×240 RGB-D, 4-pixel sampling stride, radii 2, 4, and 8 m. Backprojection uses only depth, camera intrinsics, pose, and rendered RGB colors. Simulator geometry is accessed only by the independent evaluation ray queries and wall-plane check. Color markers are a controlled association aid, not general object recognition.
+
+## Results
+
+Status: {'FAIL' if failure else 'PASS'}. Checks: {metrics.get('checks_passed', 0)}/{metrics.get('checks_total', 0)}. Maximum median distance to independent PyBullet ray hits: {metrics.get('ray_median_error_max_m', 'unavailable')} m. Minimum observed-pixel hit rate against independent rays: {metrics.get('visible_ray_hit_rate_min', 'unavailable')}. Wall surface x medians in two front views: {metrics.get('wall_x_median_by_front_view', 'unavailable')}. Detailed counts, latencies and memory updates are in results.csv, metrics.json and visualizations/memory_events.json; the plot is in visualizations/selection.png.
+
+## Failure cases and limitations
+
+{failure or 'No required check failed.'} A camera-axis threshold can retain points outside an Euclidean sphere. Only visible surfaces enter the point cloud; hidden backsides are not reconstructed. Geometry completeness here is limited to sampled visible rays, and this scene does not establish accuracy in real RGB-D data. Latencies are CPU wall-clock measurements for this run, not benchmarks across hardware.
+""".replace("\n+", "\n")
    finish_run(path, env, rows, metrics, report, failure)
    print(path)
    return 1 if failure else 0


if __name__ == "__main__":
    sys.exit(main())

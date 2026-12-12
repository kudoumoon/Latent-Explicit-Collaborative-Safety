"""E1 static PyBullet world, rendered observation, and geometric-query checks."""
import argparse
import hashlib
import json
import logging
import platform
import subprocess
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import pybullet as p

ROOT = Path(__file__).resolve().parents[2]
LOGGER = logging.getLogger("E1")


def now():
    return datetime.now(timezone.utc).isoformat()


def save_json(path, value):
    with path.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False)


def version(module):
    return getattr(module, "__version__", "unknown")


def git_snapshot():
    """Capture repository state before creating this run's output directory."""
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT,
                                         stderr=subprocess.DEVNULL, text=True).strip()
        branch = subprocess.check_output(["git", "branch", "--show-current"], cwd=ROOT,
                                         stderr=subprocess.DEVNULL, text=True).strip() or None
        changes = subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=normal"],
                                          cwd=ROOT, text=True).splitlines()
        return {"git_commit": commit, "git_branch": branch, "git_dirty": bool(changes),
                "git_status_porcelain": changes}
    except (subprocess.CalledProcessError, FileNotFoundError):
        return {"git_commit": None, "git_branch": None, "git_dirty": None,
                "git_status_porcelain": None}


def environment(command, start, git_state):
    try:
        import torch
        torch_info = {"version": torch.__version__, "cuda_runtime": torch.version.cuda}
    except ImportError:
        torch_info = {"version": "unavailable", "cuda_runtime": None}
    try:
        import importlib.metadata as metadata
        bullet_version = metadata.version("pybullet")
    except metadata.PackageNotFoundError:
        bullet_version = "unknown"
    try:
        gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                                      text=True, stderr=subprocess.DEVNULL).strip().splitlines()
    except (subprocess.CalledProcessError, FileNotFoundError):
        gpu = []
    return {"start_utc": start, "end_utc": None, "command": command,
            **git_state, "git_status_scope": "before run output directory creation",
            "data_version": "procedural E1 scene in run_e1.py",
            "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "model_weights": None, "seed": 0, "python": sys.version,
            "platform": platform.platform(), "gpu": gpu, "torch": torch_info,
            "opencv": version(cv2), "numpy": version(np), "pybullet": bullet_version}


def classify(distance, tolerance):
    if distance < -tolerance:
        return "PENETRATION"
    if distance <= tolerance:
        return "CONTACT"
    return "FREE"


def sample_path(waypoints, step):
    if step <= 0 or len(waypoints) < 2:
        raise ValueError("positive step and at least two waypoints required")
    segments = []
    for a, b in zip(waypoints[:-1], waypoints[1:]):
        a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
        count = max(2, int(np.ceil(np.linalg.norm(b - a) / step)) + 1)
        segments.extend(np.linspace(a, b, count).tolist() if not segments
                        else np.linspace(a, b, count).tolist()[1:])
    return segments


def run(out, config, checks):
    np.random.seed(config["seed"])
    client = p.connect(p.DIRECT)
    if client < 0:
        raise RuntimeError("PyBullet DIRECT connection failed")
    try:
        p.resetSimulation(physicsClientId=client)
        objects = {}

        def box(name, size, position, color):
            collision = p.createCollisionShape(p.GEOM_BOX, halfExtents=[x / 2 for x in size], physicsClientId=client)
            visual = p.createVisualShape(p.GEOM_BOX, halfExtents=[x / 2 for x in size],
                                         rgbaColor=color, physicsClientId=client)
            body = p.createMultiBody(baseMass=0, baseCollisionShapeIndex=collision,
                                     baseVisualShapeIndex=visual, basePosition=position, physicsClientId=client)
            pos, quat = p.getBasePositionAndOrientation(body, physicsClientId=client)
            objects[name] = {"id": body, "position": list(pos), "dimensions": size,
                             "rotation_xyzw": list(quat), "aabb": p.getAABB(body, physicsClientId=client)}
            return body

        ground = box("ground", [12, 8, 0.2], [6, 0, -0.1], [0.45, 0.48, 0.45, 1])
        wall = box("wall", [0.3, 3.2, 3], [4, 0, 1.5], [0.8, 0.25, 0.2, 1])
        block = box("block", [1, 1, 1], [8, 2, 0.5], [0.2, 0.4, 0.8, 1])
        thin = box("thin_wall", [0.04, 1, 3], [9, -3, 1.5], [0.2, 0.8, 0.3, 1])
        shape = p.createCollisionShape(p.GEOM_CAPSULE, radius=0.25, height=1.2, physicsClientId=client)
        agent = p.createMultiBody(baseMass=1, baseCollisionShapeIndex=shape,
                                  basePosition=[1, 0, 0.85], physicsClientId=client)
        checks["scene_metadata"] = all(len(v["position"]) == 3 and len(v["rotation_xyzw"]) == 4
                                        and len(v["aabb"]) == 2 for v in objects.values())
        checks["scene_objects"] = set(objects) == {"ground", "wall", "block", "thin_wall"}

        width, height = config["width"], config["height"]
        near, far = config["near"], config["far"]
        eye, target, up = [1, 0, 1.4], [5, 0, 1.4], [0, 0, 1]
        view = p.computeViewMatrix(eye, target, up)
        projection = p.computeProjectionMatrixFOV(config["fov_deg"], width / height, near, far)
        image = p.getCameraImage(width, height, viewMatrix=view, projectionMatrix=projection,
                                 renderer=p.ER_TINY_RENDERER, physicsClientId=client)
        rgb = np.asarray(image[2], dtype=np.uint8).reshape(height, width, 4)[:, :, :3]
        buffer = np.asarray(image[3], dtype=np.float64).reshape(height, width)
        depth = near * far / (far - (far - near) * buffer)
        valid = buffer < 1 - 1e-6
        focal = height / (2 * np.tan(np.deg2rad(config["fov_deg"]) / 2))
        intrinsics = [[float(focal), 0, (width - 1) / 2], [0, float(focal), (height - 1) / 2], [0, 0, 1]]
        view_matrix = np.asarray(view).reshape(4, 4, order="F")
        camera_to_world = np.linalg.inv(view_matrix)
        manifest = {"source": "simulator_ground_truth", "coordinate_system": {"x": "forward", "y": "lateral",
                    "z": "up", "unit": "meter"}, "objects": objects,
                    "camera": {"eye": eye, "target": target, "up": up, "fov_deg": config["fov_deg"],
                    "width": width, "height": height, "near": near, "far": far,
                    "intrinsics": intrinsics, "view_matrix_column_major": list(view),
                    "projection_matrix_column_major": list(projection),
                    "camera_to_world_row_major": camera_to_world.tolist(),
                    "depth_definition": "camera-axis z, not Euclidean ray distance"}}
        save_json(out / "geometry/scene_gt.json", manifest)
        if not cv2.imwrite(str(out / "rgb/frame_000.png"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)):
            raise RuntimeError("RGB image write failed")
        np.save(out / "depth/depth_metric.npy", depth)
        np.save(out / "depth/valid_mask.npy", valid)
        preview = cv2.applyColorMap(np.uint8(np.clip(depth / far, 0, 1) * 255), cv2.COLORMAP_TURBO)
        preview[~valid] = 0
        if not cv2.imwrite(str(out / "depth/depth_preview.png"), preview):
            raise RuntimeError("depth preview write failed")
        center = float(depth[height // 2, width // 2])
        # The central camera ray meets the front face of the wall at x=3.85.
        expected_center = objects["wall"]["aabb"][0][0] - eye[0]
        off_axis_u = width // 2 + 80
        off_axis_depth = float(depth[height // 2, off_axis_u])
        ray_scale = float(np.sqrt(1 + ((off_axis_u - intrinsics[0][2]) / focal) ** 2
                                  + ((height // 2 - intrinsics[1][2]) / focal) ** 2))
        off_axis_euclidean = off_axis_depth * ray_scale
        metrics = {"rgb_shape": list(rgb.shape), "depth_shape": list(depth.shape),
                   "rgb_channel_std": np.std(rgb, axis=(0, 1)).tolist(),
                   "valid_depth_ratio": float(valid.mean()),
                   "depth_min_m": float(depth[valid].min()) if valid.any() else None,
                   "depth_max_m": float(depth[valid].max()) if valid.any() else None,
                   "center_depth_m": center, "center_wall_axial_distance_m": expected_center,
                   "center_depth_absolute_error_m": abs(center - expected_center),
                   "off_axis_pixel_uv": [off_axis_u, height // 2],
                   "off_axis_axial_depth_m": off_axis_depth,
                   "off_axis_euclidean_ray_distance_m": off_axis_euclidean}
        checks["rgb_valid"] = rgb.shape == (height, width, 3) and bool(np.any(np.std(rgb, axis=(0, 1)) > 0))
        checks["depth_finite"] = bool(np.isfinite(depth).all())
        checks["depth_valid_ratio"] = 0.01 < metrics["valid_depth_ratio"] < 1.0
        checks["depth_range"] = bool(valid.any()) and bool(np.all(depth[valid] >= near)) and bool(np.all(depth[valid] <= far + 1e-3))
        checks["depth_center_wall"] = bool(valid[height // 2, width // 2]) and abs(center - expected_center) < 0.05
        checks["depth_off_axis_definition"] = (bool(valid[height // 2, off_axis_u])
                                                and abs(off_axis_depth - expected_center) < 0.05
                                                and off_axis_euclidean - off_axis_depth > 0.05)
        checks["camera_pose"] = np.allclose(camera_to_world[:3, 3], eye, atol=1e-6)

        obstacles = [wall, block, thin]

        def clearance(position, bodies=obstacles):
            p.resetBasePositionAndOrientation(agent, position, [0, 0, 0, 1], physicsClientId=client)
            distances = [float(contact[8]) for body in bodies for contact in
                         p.getClosestPoints(agent, body, distance=20, physicsClientId=client)]
            if not distances:
                raise RuntimeError("No obstacle within 20 m query range")
            return min(distances)

        cases = {"free_position": ([1, 0, 0.85], "FREE"),
                 "wall_contact": ([3.6, 0, 0.85], "CONTACT"),
                 "inside_wall": ([4, 0, 0.85], "PENETRATION"),
                 "past_wall": ([5, 0, 0.85], "FREE")}
        results = {}
        for name, (position, expected) in cases.items():
            distance = clearance(position)
            status = classify(distance, config["contact_tolerance_m"])
            results[name] = {"position": position, "clearance_m": distance, "status": status, "expected": expected}
            checks[name] = status == expected

        def path_result(waypoints, step, bodies=obstacles):
            samples = sample_path(waypoints, step)
            distances = [clearance(point, bodies) for point in samples]
            minimum = min(distances)
            return {"sample_count": len(samples), "step_max_m": step,
                    "min_clearance_m": minimum, "status": classify(minimum, config["contact_tolerance_m"])}

        forward = [[1, 0, 0.85], [5, 0, 0.85]]
        detour = [[1, 0, 0.85], [1, 2.5, 0.85], [5, 2.5, 0.85]]
        for name, waypoints, expected in [("forward_path", forward, "PENETRATION"),
                                          ("detour_path", detour, "FREE")]:
            result = path_result(waypoints, config["trajectory_step_m"])
            result.update({"waypoints": waypoints, "expected": expected})
            results[name] = result
            checks[name] = result["status"] == expected
        thin_path = [[8.5, -3, 0.85], [9.5, -3, 0.85]]
        sensitivity = {str(step): path_result(thin_path, step, [thin])
                       for step in config["sensitivity_steps_m"]}
        results["thin_wall_sensitivity"] = {"waypoints": thin_path, "wall_thickness_m": 0.04,
                                             "agent_radius_m": 0.25, "steps": sensitivity}
        # Plot the measured clearances. Preserve signed values and the coarse miss.
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        steps = [float(step) for step in sensitivity]
        values = [item["min_clearance_m"] for item in sensitivity.values()]
        fig, axis = plt.subplots(figsize=(6, 3.5))
        axis.plot(steps, values, marker="o")
        axis.axhline(0, color="black", linewidth=0.8)
        axis.set(xlabel="Maximum trajectory sample spacing (m)",
                 ylabel="Minimum signed clearance (m)",
                 title="Thin wall detection sensitivity")
        fig.tight_layout()
        fig.savefig(out / "collision/sampling_sensitivity.png", dpi=140)
        plt.close(fig)
        checks["thin_wall_fine_detected"] = sensitivity[str(min(config["sensitivity_steps_m"]))]["status"] == "PENETRATION"
        checks["thin_wall_coarse_missed"] = sensitivity[str(max(config["sensitivity_steps_m"]))]["status"] == "FREE"
        metrics["checks_passed"] = sum(checks.values())
        metrics["checks_total"] = len(checks)
        save_json(out / "collision/results.json", results)
        save_json(out / "metrics.json", metrics)
        return results, metrics
    finally:
        p.disconnect(physicsClientId=client)


def report(out, config, env, checks, results, metrics, failure):
    lines = ["# E1 Static Physics World — Experiment Report", "", "## Purpose and hypothesis", "",
             "Test whether a static PyBullet scene can render RGB and metric axial depth, retain simulator ground truth, and distinguish free space, contact, and penetration along complete sampled paths.", "",
             "## Environment and inputs", "", f"- Start: {env['start_utc']}", f"- End: {env['end_utc']}",
             f"- Command: `{env['command']}`", f"- Python: {env['python'].split()[0]}",
             f"- PyBullet: {env['pybullet']}; OpenCV: {env['opencv']}; NumPy: {env['numpy']}",
             f"- GPU: {', '.join(env['gpu']) or 'not detected'} (not used by E1)",
             f"- Git commit: {env['git_commit'] or 'unavailable (directory is not a Git repository)'}",
             f"- Git branch: {env['git_branch'] or 'unavailable'}; dirty before run: {env['git_dirty']}",
             f"- Source SHA-256: `{env['source_sha256']}`",
             f"- PyTorch: {env['torch']['version']}; CUDA runtime: {env['torch']['cuda_runtime']}",
             f"- Data: {env['data_version']}; seed: {env['seed']}; model weights: none", "",
             "- Full configuration: [config.json](config.json)", "",
             "## Scene and method", "",
             "Ground, wall, independent block, thin wall, capsule agent, and a 640×480 camera in PyBullet DIRECT mode. X is forward, Y lateral, Z up. The renderer uses TinyRenderer. The depth buffer is converted to camera-axis metric depth. The center ray is compared against the wall front face. Collision clearance comes from PyBullet getClosestPoints; ground contact is excluded from obstacle risk. Sampled paths use the configured maximum spacing. Ground truth remains in scene_gt.json and is not supplied to an observation-derived verifier.", "",
             "## Test cases and actual results", "", "| Check | Result |", "|---|---|" ]
    lines += [f"| {name} | {'PASS' if passed else 'FAIL'} |" for name, passed in checks.items()]
    if metrics:
        lines += ["", f"Valid depth ratio: {metrics['valid_depth_ratio']:.4f}. Center wall depth error: {metrics['center_depth_absolute_error_m']:.6f} m. Off-axis axial depth: {metrics['off_axis_axial_depth_m']:.6f} m; corresponding Euclidean ray distance: {metrics['off_axis_euclidean_ray_distance_m']:.6f} m."]
    for name, result in results.items():
        if "status" in result:
            lines.append(f"- {name}: {result['status']}, minimum/point clearance {result.get('min_clearance_m', result.get('clearance_m')):.6f} m.")
    if "thin_wall_sensitivity" in results:
        lines.append("- Thin wall sampling: " + ", ".join(f"{step} m → {value['status']} ({value['sample_count']} samples)" for step, value in results["thin_wall_sensitivity"]["steps"].items()) + ".")
        lines += ["", "![Measured signed clearance by sampling spacing](collision/sampling_sensitivity.png)"]
    lines += ["", "## Failures and interpretation", "", failure or ("No runtime failures. Failed checks, if any, are shown above."),
              "The 1.0 m thin-wall case returned FREE even though the path crosses the wall. This is an observed false-safe result caused by coarse sampling. The 0.02 m case detected penetration. The 0.5 m case happened to sample the wall center, so its success does not imply that all 0.5 m grids are safe. The chosen contact tolerance is a predefined numerical boundary, not a tuned performance metric.", "",
              "## Limitations and E2 gate", "",
              "E1 verifies a simulator scene, camera output, and geometric queries against simulator ground truth. It does not test RGB-D reconstruction, historical memory, DiT features, or long-term interactive consistency. E2 may be considered only after a researcher reviews these outputs and limitations. No E2 experiment was run."]
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--step", type=float, default=0.02, help="maximum trajectory sample spacing, metres")
    args = parser.parse_args()
    if args.step <= 0:
        parser.error("--step must be positive")
    start = now()
    git_state = git_snapshot()
    run_name = datetime.now(timezone.utc).strftime("run_%Y%m%d_%H%M%S_%f")
    out = ROOT / "outputs/E1_static_physics_world" / run_name
    out.mkdir(parents=True, exist_ok=False)
    for name in ("rgb", "depth", "geometry", "collision"):
        (out / name).mkdir()
    log = logging.FileHandler(out / "run.log", encoding="utf-8")
    log.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    LOGGER.addHandler(log)
    LOGGER.setLevel(logging.INFO)
    config = {"experiment": "E1_static_physics_world", "seed": 0, "width": 640,
              "height": 480, "fov_deg": 70, "near": 0.1, "far": 20.0,
              "contact_tolerance_m": 0.001, "trajectory_step_m": args.step,
              "sensitivity_steps_m": [0.02, 0.1, 0.5, 1.0]}
    command = " ".join([sys.executable, str(Path(__file__).resolve()), *sys.argv[1:]])
    env = environment(command, start, git_state)
    save_json(out / "config.json", config)
    LOGGER.info("Starting E1 in %s", out)
    checks, results, metrics, failure = {}, {}, {}, None
    try:
        results, metrics = run(out, config, checks)
        LOGGER.info("Checks: %d/%d passed", sum(checks.values()), len(checks))
        if not all(checks.values()):
            failure = "One or more required checks failed. Inspect metrics.json and collision/results.json."
    except Exception:
        failure = traceback.format_exc()
        LOGGER.error("E1 failed:\n%s", failure)
    finally:
        env["end_utc"] = now()
        env["status"] = "PASS" if not failure and checks and all(checks.values()) else "FAIL"
        save_json(out / "environment_report.json", env)
        save_json(out / "checks.json", checks)
        if failure:
            (out / "failure.txt").write_text(failure, encoding="utf-8")
        report(out, config, env, checks, results, metrics, failure)
        LOGGER.info("E1 %s; output: %s", env["status"], out)
        log.close()
        LOGGER.removeHandler(log)
    print(out)
    return 0 if env["status"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())

# E1 Static Physics World — Experiment Report

## Purpose and hypothesis

Test whether a static PyBullet scene can render RGB and metric axial depth, retain simulator ground truth, and distinguish free space, contact, and penetration along complete sampled paths.

## Environment and inputs

- Start: 2026-12-12T09:30:59.453718+00:00
- End: 2026-12-12T09:31:00.990768+00:00
- Command: `/root/miniconda3/envs/wm_safety/bin/python /root/autodl-tmp/yuetao/world_model_safety/experiments/E1_static_physics_world/run_e1.py`
- Python: 3.10.22
- PyBullet: 3.2.7; OpenCV: 4.11.0; NumPy: 1.26.4
- GPU: NVIDIA GeForce RTX 4090, NVIDIA GeForce RTX 4090 (not used by E1)
- Git commit: unavailable (directory is not a Git repository)
- Source SHA-256: `fd3e82cebc33815203e6e2a0d29cee4bb8e8d6732109994a6d4fa1a53af4bb7e`
- PyTorch: 2.8.0+cu128; CUDA runtime: 12.8
- Data: procedural E1 scene in run_e1.py; seed: 0; model weights: none

- Full configuration: [config.json](config.json)

## Scene and method

Ground, wall, independent block, thin wall, capsule agent, and a 640×480 camera in PyBullet DIRECT mode. X is forward, Y lateral, Z up. The renderer uses TinyRenderer. The depth buffer is converted to camera-axis metric depth. The center ray is compared against the wall front face. Collision clearance comes from PyBullet getClosestPoints; ground contact is excluded from obstacle risk. Sampled paths use the configured maximum spacing. Ground truth remains in scene_gt.json and is not supplied to an observation-derived verifier.

## Test cases and actual results

| Check | Result |
|---|---|
| scene_metadata | PASS |
| scene_objects | PASS |
| rgb_valid | PASS |
| depth_finite | PASS |
| depth_valid_ratio | PASS |
| depth_range | PASS |
| depth_center_wall | PASS |
| depth_off_axis_definition | PASS |
| camera_pose | PASS |
| free_position | PASS |
| wall_contact | PASS |
| inside_wall | PASS |
| past_wall | PASS |
| forward_path | PASS |
| detour_path | PASS |
| thin_wall_fine_detected | PASS |
| thin_wall_coarse_missed | PASS |

Valid depth ratio: 0.6678. Center wall depth error: 0.000001 m. Off-axis axial depth: 2.849999 m; corresponding Euclidean ray distance: 2.927550 m.
- free_position: FREE, minimum/point clearance 2.600000 m.
- wall_contact: CONTACT, minimum/point clearance -0.000000 m.
- inside_wall: PENETRATION, minimum/point clearance -0.400000 m.
- past_wall: FREE, minimum/point clearance 0.600000 m.
- forward_path: PENETRATION, minimum/point clearance -0.400000 m.
- detour_path: FREE, minimum/point clearance 0.650000 m.
- Thin wall sampling: 0.02 m → PENETRATION (51 samples), 0.1 m → PENETRATION (11 samples), 0.5 m → PENETRATION (3 samples), 1.0 m → FREE (2 samples).

![Measured signed clearance by sampling spacing](collision/sampling_sensitivity.png)

## Failures and interpretation

No runtime failures. Failed checks, if any, are shown above.
The 1.0 m thin-wall case returned FREE even though the path crosses the wall. This is an observed false-safe result caused by coarse sampling. The 0.02 m case detected penetration. The 0.5 m case happened to sample the wall center, so its success does not imply that all 0.5 m grids are safe. The chosen contact tolerance is a predefined numerical boundary, not a tuned performance metric.

## Limitations and E2 gate

E1 verifies a simulator scene, camera output, and geometric queries against simulator ground truth. It does not test RGB-D reconstruction, historical memory, DiT features, or long-term interactive consistency. E2 may be considered only after a researcher reviews these outputs and limitations. No E2 experiment was run.

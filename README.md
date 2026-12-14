# World Model Safety

This repository investigates safety verification for long-running interactive video world models. The research question is whether an external explicit geometry record and, in later stages, internal DiT features can help assess candidate actions while preserving physical consistency. E1 validates a static PyBullet scene. E1.5 studies RGB-D surface observations and camera-centered selection. E1.6 evaluates predicted candidate trajectories against observed surface envelopes. E2 compares three memory policies. These controlled experiments do not evaluate learned reconstruction or a video generator.

## Repository layout

- [E1.7](experiments/E1_7_verification/design.md) compares trajectory checks. [E1.8](docs/E1_8_review_zh.md) holds Sweep fixed and tests the effects of rear and side observations on safety decisions. The [backbone plan](docs/backbone_plan.md) lists future model studies.
- `experiments/E1_static_physics_world/` contains the E1 runner and archived initial script.
- `experiments/E1_5_spatial_perception/`, `experiments/E1_6_trajectory_verification/`, and `experiments/E2_spatial_memory/` contain stage runners. Shared modules are in `src/wms/`.
- `src/` is reserved for reusable code; `configs/` for future experiment configurations.
- `scripts/` contains environment activation; `docs/` contains research review notes.
- `outputs/` contains run-specific artifacts. Small configurations, metrics, reports, and selected visual evidence are tracked. Large arrays and logs stay local.
- `checkpoints/` and `logs/` are local artifact directories.

## Environment and E1 run

The project has been tested in the `wm_safety` Conda environment with Python 3.10, PyBullet 3.2.7, OpenCV 4.11.0, NumPy 1.26.4, and Matplotlib 3.10.9. The existing `scripts/activate_wm_safety.sh` uses machine-specific Conda paths and proxy settings. Review it before sourcing on another host. The local `env.sh` is excluded from Git.

```bash
source scripts/activate_wm_safety.sh
python experiments/E1_static_physics_world/run_e1.py --step 0.02
python experiments/E1_5_spatial_perception/run.py
python experiments/E1_6_trajectory_verification/run.py
python experiments/E2_spatial_memory/run.py
```

Each run creates a unique directory under `outputs/<experiment>/`. Review `report.md`, `metrics.json`, `results.csv` where present, and `environment_report.json` together. E1 also writes `checks.json` and `collision/results.json`. Simulator ground truth remains separate from observation-derived geometry. All current stages use CPU and PyBullet TinyRenderer.

## Version and experiment records

Use `main` for reviewed stable code. Develop later stages on branches such as `feature/e1.5`, `feature/e1.6`, and `feature/e2-memory`. Merge after researcher review. Use concise commit subjects with `init:`, `exp:`, `fix:`, or `docs:`. Create milestone tags only after reviewing the corresponding commit. Do not treat a tag as evidence that an experiment passed.

Before each important experiment, check `git status --short --branch` and `git rev-parse HEAD`. The E1 runner records the actual commit, branch, dirty state, source SHA-256, configuration, seed, versions, command, and UTC start/end times. A dirty worktree is recorded explicitly. Preserve all failed runs. Check ignored local artifacts before moving hosts, since Git does not transfer raw depth arrays or logs.

The project follows the experimental authenticity rules in `AGENTS.md`. Results, including failures and negative findings, must be reported from actual runs.

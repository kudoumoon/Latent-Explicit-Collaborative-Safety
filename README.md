# World Model Safety

This repository investigates safety verification for long-running interactive video world models. The research question is whether an external explicit geometry record and, in later stages, internal DiT features can help assess candidate actions while preserving physical consistency. E1 currently validates a static PyBullet scene, camera rendering, and geometric collision queries. It does not evaluate learned reconstruction, world memory, or a video generator.

## Repository layout

- `experiments/E1_static_physics_world/` contains the E1 runner and archived initial script.
- `src/` is reserved for reusable code; `configs/` for future experiment configurations.
- `scripts/` contains environment activation; `docs/` contains research review notes.
- `outputs/` contains run-specific artifacts. Small configurations, metrics, reports, and selected visual evidence are tracked. Large arrays and logs stay local.
- `checkpoints/` and `logs/` are local artifact directories.

## Environment and E1 run

The project has been tested in the `wm_safety` Conda environment with Python 3.10, PyBullet 3.2.7, OpenCV 4.11.0, NumPy 1.26.4, and Matplotlib 3.10.9. The existing `scripts/activate_wm_safety.sh` uses machine-specific Conda paths and proxy settings. Review it before sourcing on another host. The local `env.sh` is excluded from Git.

```bash
source scripts/activate_wm_safety.sh
python experiments/E1_static_physics_world/run_e1.py --step 0.02
```

Each run creates a unique directory under `outputs/E1_static_physics_world/`. Review `report.md`, `checks.json`, `metrics.json`, `collision/results.json`, and `environment_report.json` together. Ground truth in `geometry/scene_gt.json` must remain separate from future observation-derived geometry. E1 uses CPU and PyBullet TinyRenderer.

## Version and experiment records

Use `main` for reviewed stable code. Develop later stages on branches such as `feature/e1.5`, `feature/e1.6`, and `feature/e2-memory`. Merge after researcher review. Use concise commit subjects with `init:`, `exp:`, `fix:`, or `docs:`. Create milestone tags only after reviewing the corresponding commit. Do not treat a tag as evidence that an experiment passed.

Before each important experiment, check `git status --short --branch` and `git rev-parse HEAD`. The E1 runner records the actual commit, branch, dirty state, source SHA-256, configuration, seed, versions, command, and UTC start/end times. A dirty worktree is recorded explicitly. Preserve all failed runs. Check ignored local artifacts before moving hosts, since Git does not transfer raw depth arrays or logs.

The project follows the experimental authenticity rules in `AGENTS.md`. Results, including failures and negative findings, must be reported from actual runs.

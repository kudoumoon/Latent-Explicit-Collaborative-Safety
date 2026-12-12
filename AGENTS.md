# Repository Guidelines

## Experimental Authenticity & Anti-Result-Shaping（实验真实性与反结果导向修饰）

**最高优先级科研规范。** 适用于后续所有代码修改、实验设计、执行和结果分析。研究必须发现真实问题、验证真实假设并报告真实结论。科学真实性高于指标表现、表面鲁棒性和预期结论。宁可实验失败，也不能通过代码修饰制造成功。

1. **真实性优先。** 结果只能来自真实运行、真实数据和真实计算。不得伪造、修改、美化或选择性呈现结果。
2. **不迎合预期。** 不得为使指标接近目标或方法显得有效而人为调整实验逻辑、评价标准、阈值或数据处理。
3. **严格控制 fallback。** 不得为维持运行随意加入大量兜底分支、启发式替代方案或过度防御机制。
4. **暴露失败。** 不得捕获异常后返回虚假默认值、跳过不利样本或自动替换失败结果。明确记录实验失败及其原因。
5. **说明必要机制。** 确需 fallback 或异常处理时，记录技术必要性、触发条件及其对结果和结论的潜在影响。
6. **保留原始证据。** 保存原始日志、指标、失败记录和配置，不得只保留较好的运行结果。
7. **接受负面结果。** 如实报告未达预期、性能下降和实验失败。不得为了证明想法而修改实验。
8. **防止结果导向过拟合。** 不得反复调参至理想结果后声称结论具有普遍性。必要的参数搜索须记录范围、过程和所有结果。

## Project Structure & Module Organization

`experiments/E1_static_physics_world/run_e1.py` implements the current PyBullet scene and collision experiment. `outputs/E1_static_physics_world/` holds generated RGB, depth, geometry, and collision results. `logs/` is for run records. `scripts/` contains environment activation. `src/`, `configs/`, `docs/`, and `checkpoints/` are present but currently empty. Put reusable code in `src/` as the project grows.

## Build, Test, and Development Commands

- `source scripts/activate_wm_safety.sh` activates the `wm_safety` Conda environment and sets local paths.
- `python experiments/E1_static_physics_world/run_e1.py` runs the E1 scene, saves artifacts, and checks expected collision classifications.
- `python -m py_compile experiments/E1_static_physics_world/run_e1.py` checks Python syntax without running the simulation.

The activation script contains machine-specific paths and proxy settings. Review them before running elsewhere.

## Coding Style & Naming Conventions

Use four-space Python indentation, `snake_case` for functions and variables, and descriptive experiment names such as `E1_static_physics_world`. Match nearby code style. No formatter or linter configuration is currently present.

## Testing Guidelines

The E1 script uses Python assertions for its expected classifications. Run it after relevant changes and inspect `outputs/E1_static_physics_world/collision/results.json` alongside the console output. Add focused tests for new reusable functions. Preserve failed runs and the configuration that produced them.

## Commit & Pull Request Guidelines

This directory has no Git history, so no existing commit convention can be inferred. Use concise imperative commit subjects. Pull requests should describe the change, link relevant issues, include exact verification commands, and report all material results and failures.

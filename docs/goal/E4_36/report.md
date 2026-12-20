# E4.36　已知局部通行变化的图像标定

[冻结设计与初版否决](../../../experiments/E4_36_constraint/design.md) · [运行](data/record.json) · [封存](data/seal.json) · [盲测](data/predictions.jsonl) · [见证](data/verification.jsonl) · [配对](data/pairs.jsonl) · [分组](data/summary.json) · [代价](data/cost.json)

**问题**　对交互约束的生成后评价先用可判真的几何变化标定。4 个结构模板和 6 个槽，4,116 个唯一对。追加位姿校正后每种量尺 5,460 条，不能增加独立样本数。人工开闭和编辑都是真实装置变化，不计为 HY 失效。

**结果**　主双侧量尺在理想条件下，静态原样与纯外观均为原穿透 212/212、原允许 107/124 双侧可判，未出现翻转误报。其余 17 条未决。人工改画从穿透到允许、从允许到穿透各完整检出 107/124。双侧较单侧提升 22/248，即 8.87 个百分点（按槽重采样区间 7.26–9.84）。正常动态各检出 18/26，不能将它们归于模型失真。遮挡、视野外与无纹理的重访全未决。

**失败与取舍**　半像素视差压力下，原允许变穿透仅检出 42/124，82 个未决。另一方向检出 107/124。虽然 44 个穿透见证均通过真距离核对，但只检出栏杆，整体检出低于 50%，另外三类各 0/6 布置，均未达 3/6。未校正的正偏位姿在静态原样出现 1 条假阻塞。依协议暂停从整数视差量尺向 HY 画面外推。保留理想成像下的标定，不据此判断 B 现象是否存在。见[独立复核](review.md)，PASS-NEGATIVE。

39d9aea 单线程 CPU 22 s，GPU 0。maps 与 records.sha256 留在运行号对应私有目录。在仓库根用 `PYTHONPATH=src python -B -m experiments.E4_36_constraint.metrics docs/goal/E4_36/data/pairs.jsonl | cmp - docs/goal/E4_36/data/summary.json` 复算。

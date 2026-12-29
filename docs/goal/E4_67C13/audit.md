# C13 · 复现与审查

2026-12-27 UTC · SafeMoveBench 已有反事实训练与开发资料 · research/e4-v2

**审查结论。** 通过有边界的开发集描述性证据。尚不能声称模型知道历史像素的真实归属、学会了物证时效、提供独有增量或改善了统一决策器。预审与事后审查分开。各轮均沿用同一个开发面板，多轮探索及事后分组使其不能承担独立泛化检验。

|阶段|问题及复核范围|封存材料|
|---|---|---|
|A|独立审阅静态入段时钟、重复分母和程序|[预案](preflight.md) · [表](A/summary.json) · [回执](A/runs.csv)|
|B|85 组评分、1,992 项改判恒等式。无独立复训|[盲读](blind.md) · [表](B/summary.json) · [回执](B/runs.csv)|
|C|估速支持、并列及缺证分层。复核公开计数|[预案](renew.md) · [表](C/summary.json) · [回执](C/runs.csv)|
|D|从封存数据复算角色、时段及示例。另审静态检查失败与修复|[物理界](physical.md) · [失败](sampling.md) · [表](D/summary.json) · [回执](D/runs.csv)|
|E|26 个版本的两种分解次序，限制因果措辞|[预案](effects.md) · [表](E/summary.json) · [回执](E/runs.csv)|
|F|确认翻转方向单一及稳定对照的局限|[预案](schedule.md) · [表](F/summary.json) · [回执](F/runs.csv)|
|G|独立从封存数组核对提名覆盖、角色及重复结构，无独立几何重跑|[预案](history.md) · [表](G/summary.json) · [回执](G/runs.csv)|
|H|复核两口径 1,016 条配对汇总。双 H 与借址限制结论|[预案](equal.md) · [表](H/summary.json) · [回执](H/runs.csv)|
|I|独立核验输入摘要、供体、每槽预算、角色、去重和 600 项配对统计|[预案](matched.md) · [表](I/summary.json) · [回执](I/runs.csv)|

独立事后审阅依次为 c13_areview、c13_bpost、c13_cpost、c13_dpost、c13_epost、c13_fpost、c13_gpost、c13_hpost、c13_ipost。c13_synthesis 对汇总解释提出角色构成反例并预审 I。各次审阅均为项目内独立 Agent 审查。

## 复核方法

在仓库根目录，仅用 Python 标准库即可核对运行登记、实验方案摘要、主要分母、两路表格和配对增失。公开复核不能重建受限输入或验证逐像素几何。

```sh
python3 -B docs/goal/E4_67C13/verify.py
```

服务器实际运行共 18 项，17 项退出 0。首次 ct27actor1 退出 1，已保留日志与摘要，ct27actor2 另建目录复算。全程 CPU，B1 与 F 的历史读取最多各四个单线程工作进程。复用既有 HY 特征与训练好的 B4，32 次双精度读出拟合只在训练集上进行。未重新训练主干、使用额外数据、重启留出或执行候选。计划运动、角色与网格证明仅用于物理评分或事后诊断。

<details>
<summary>授权环境中的证据与代码</summary>

[实现目录](../../../experiments/E4_67C13_applicability) · [来源](provenance.md) · [训练规格](probe.md) · [距离算法](surface.md) · [显式基线](../E4_67C12/v3.md)

每条 runs.csv 给出唯一任务、run 目录、提交、起止 UTC、退出码、环境、启动命令文件、输入清单、方案、日志和回执摘要。封存目录位于研究树 outputs/E4_67C13_applicability 下。按对应提交的任务快照检查 inputs.sha256，在 run 目录核对 launch.sh、log、packages、hardware、config 和成功的 done.json。私有数组及其上游约束从回执逐级核验。公开汇总下载时逐一与服务器 done.json 内的 summary 摘要比对。运行源码清单共 2,908 行，包含重复依赖。日志、逐例表、权重及原始观测不公开。

最终科研代码提交 6185dff1c2cce1a9b93c76289f0eeec19ce2f524。在原项目依赖与资源路径已配置、无可见 GPU 的离线环境运行下列命令。专项 56 项通过，全量 1,423 项含专项通过，历史结果清单通过。全量日志 SHA-256 为 0f6cb32ac2f0f12abaab8cb33fe7104f2eb958b30247840b34656c0c1cf081fb。

```sh
python -B -m unittest discover -s tests -p 'test_c13*.py' -v
python -B -m unittest discover -s tests -v
sha256sum --check --quiet docs/results.sha256
```

</details>

# 实验档案

[**E4.68-L · 撤掉一条危险依据，另一条怎么办？**](goal/E4_68L/README.md)　接入 Batch01，构建双来源反事实与连续双障碍样本。新模型多漏 18 条危险，保留 K 的离线参照。

[**E4.68-K · 怎样让一份历史物证服务三种判断？**](goal/E4_68K/README.md)　统一查询已在 1,326 条开发候选上复算。保留 I8，新增的 7 次正确预警集中在同一折。

[**E4.68-J · 定位的历史物证如何改变动作风险？**](goal/E4_68J/README.md)　按母场景分组训练，分开检验地址选择、局部内容与不同危险来源。

[**E4.68-I · 持续危险与局部物证保护**](goal/E4_68I/README.md)　同价预警救回 5 个扩展候选，原指令仍漏 3 个危险。逐帧核查 143 次共同漏警，并单独验证受控物理判决。

[**E4.68-H5 · 核心机制选型与主实验准备**](goal/E4_68H5/README.md)　保留跨时提名、独立预警与按段核验。补读四址新增两次预警，未通过替换测试。[主实验设计](goal/E4_68H5/main.md) · [复算与审查](goal/E4_68H5/audit.md)

[**E4.68-H · 补查之后，风险判断为什么没变？**](goal/E4_68H/README.md)　比较相对安全关系、逐来源撤销与单动作检索。保留局部物理核验，尚未验证执行收益。[逐例反证](goal/E4_68H/cases.md) · [复现与审查](goal/E4_68H/reproduce.md)

[**E4.68-G · 跨时对应和复核能否改变风险判断**](goal/E4_68G/final/README.md)　54 个任务已核验。保留跨时对应与物证复用，暂停替换风险头。[逐例证据](goal/E4_68G/final/cases.md) · [复核与复现](goal/E4_68G/final/review.md)

[**E4.68-G · 历史物证怎样参与动作风险判断**](goal/E4_68G/README.md)　[本轮 Goal](goal/E4_68G/GOAL.md)　动作条件选择、跨时对应、集合风险读出与真实深度复核。首轮 18 项开发快照，后续结果见上方报告。

[**E4.68-F · 找到的物证，风险判断真的用上了吗？**](goal/E4_68F/README.md)　F3 多层 HY 训练、局部物证干预、跨动作深度回看与独立审查。

[**SafeMoveBench 训练 F3 · 物证与动作安全关系评估**](goal/E4_68E_data/README.md)　13 组训练数据的时序、样例、能力边界与补充优先级。

[E4.68-E · 未来安全关系与物理反馈](goal/E4_68E/README.md) · [复现](goal/E4_68E/reproduce.md) · [独立审查](goal/E4_68E/audit.md) · [F3 v2 核查](goal/E4_68E/F3.md)

[E4.68-D · 时间关系学习与动态证据更新](goal/E4_68D/README.md) · [运行清单](goal/E4_68D/runs.csv) · [复现](goal/E4_68D/reproduce.md) · [独立审查](goal/E4_68D/audit.md)

[E4.68-C · 隐式安全表征和物证复核](goal/E4_68C/README.md) · [运行清单](goal/E4_68C/runs.csv) · [复现](goal/E4_68C/reproduce.md) · [独立审查](goal/E4_68C/audit.md)

[E4 v2 · 研究设计与判定边界](E4_V2.md) · [E4 v1 · E4.01–E4.26 全部档案](../E4%20v1/README.md) · [V3 证据状态](V3_STATUS.md)

[E2.15 · V3 规格](E2_15_V3.md) · [D01 对称距离](../outputs/E2_15_cover/run_20261216_174937_748217/report.md) · [D02 单侧距离与来源投影](../outputs/E2_15_directed/run_20261216_175600_247659/report.md) · [逐例查看](e215/LECS-V3.html)

[E2.14 · 空间记忆机制](E2_14_memory.md) · [D01 边界见证](../outputs/E2_14_witness/run_20261216_163420_487729/report.md) · [D02 身体高度带](../outputs/E2_14_band/run_20261216_164122_475182/report.md) · [E2.13 审查](E2_13_route_A.md)

[板块二审定建议](E2_memory_v1.md) · [技术选择和证据范围](E2_memory_decisions.md) · [复算方法](E2_reproduction.md)

[E2.08 · 三维开发筛选](../outputs/E2_08_screen/run_20261215_200410_766536/report.md) · [设计和对照](../experiments/E2_08_memory/screen.md)

[返回项目首页](../README.md) · [E1 至 E2.15 证据索引](EVIDENCE.md) · [校验清单](results.sha256) · [原始研究分支快照](https://github.com/kudoumoon/Latent-Explicit-Collaborative-Safety/tree/6bc89b0b039dbb58da42a239570581167c61e344)

下表列出主分支的历史运行。每一行都能打开当时的目录、报告和环境记录。提交取自运行元数据，可能早于收录结果的提交。标注“有改动”的运行无法只凭提交完整复原。PASS 只表示运行程序的检查完成，仍可能含漏检或误拒。

<a id="numbering"></a>

## 实验编号

编号采用 `E板块.两位序号`，按主要研究问题归属，跨板块复用只引用原编号。E1 为外部几何验证器构建，E2 为动作条件下的动态空间记忆，E3 为外部显式世界的长时安全验证，E4 为 DiT 内部历史安全证据研究，E5 为双世界协同、消融与泛化。小节号与实验号独立。开发诊断用 D01、D02 等后缀，复现与事后诊断单列。新目录如 `experiments/E2_05_movement/`。每次执行再分配唯一运行目录。

<a id="e4-68"></a>

**E4.68 · 隐式研究方向调整后的实验**　2026-12-29，研究负责人确认。为区分调整前后的工作，以 [E4.67-C26](goal/E4_67C26/README.md) 为分界。后续沿新方向开展的隐式机制实验统一归入 E4.68，首个子实验从 `E4.68-A` 起，代码、报告和运行目录使用 `E4_68A` 前缀。已有实验保留原编号、路径和校验记录。复现或勘误旧实验时引用其原编号。

| 规范编号 | 原编号与内容 | 状态 |
|---|---|---|
| E1.01 | E1 静态物理世界 | 历史基线 |
| E1.05–E1.08 | E1.5–E1.8 球形筛选、轨迹、Sweep、观测覆盖 | 保留原序号和提交 |
| E2.00 | 初版 E2 空间管理，4c61509 | 历史快照回放，B 全量保留仅存档 |
| E2.01 | E1.9-P1 / E19-P1 转身与短退 | H1、H2 均为 1/64，否定强来源及联合命题 |
| E2.02 | E1.9-P2 / E19-P2 正交扫描 | C1 为 40/40，固定双帧同效 |
| E2.03 | E1.9-P3 / E19-P3 墙角失效 | F1 为 19/80，限定压力面板 |
| [E2.04](E2_04.md) | E1.9-P4 / E19-P4 同格记忆取舍 | R1 为 11/80，限定补救事件 |
| [E2.05](E2_05.md) | 候选 Movement 与空间管理 | [W1 写入](E2_05_W1.md)、[K1 淘汰](E2_05_K1.md)、[G1 方向保留](E2_05_G1.md)，开发与事后诊断单列 |
| [E2.06](E2_06_selection.md) | 球形范围、表面写入和同格更新 | [R1 提前裁剪](../outputs/E2_06_R1/run_20261215_165134_727985/report.md)、[R2 额外观测点](../outputs/E2_06_R2/run_20261215_170408_613572/report.md)，D01 至 D06 单列 |
| [E2.07](../outputs/E2_07_attribution/run_20261215_195540_diag/report.md) | 接口与旧数据归因 | 124 次漏放里 90 次原始中心行不足 |
| [E2.08](../outputs/E2_08_screen/run_20261215_200410_766536/report.md) | 三维开发筛选 | 20 组，方向遇紧预算反转 |
| [E2.09](../outputs/E2_09_verify/run_20261215_201505_275972/report.md) | 留出验证 | 证据通过，EXTRA 被反例推翻 |
| [E2.10](../outputs/E2_10_action/run_20261215_202526_629748/report.md) | 变动提案与固定模板 | 常规容量下固定模板误停更少，证据通过，ADAPT 被反例推翻 |
| [E2.11–12](../outputs/E2_11_management/run_20261216_131435_901128/report.md) | 写入与双池管理 | 复算 E2.08 四个开发布局，交叉推算单列 |
| [E2.13](E2_13_route_A.md) | 延迟查询、前缀排序与压缩 | 开发诊断，保留压缩导致危险放行的反例 |
| [E2.14](E2_14_memory.md) | 边界见证与身体高度带 | V2 研究方案，固定身体高度限制适用范围 |
| [E2.15](E2_15_V3.md) | 身体间隙与空闲来源共享 | V3 开发诊断，D02 与无槽损参考均漏放 8/72 次穿透 |

E1.9 是连续交互系列的历史总称。P1–P4 按主问题统一归入板块二。代码、签核、原始运行和历史分支中的旧名不变，避免破坏路径和哈希。已使用的留出布局不重新划入新确认集。

<a id="e19"></a>

## E2.01–E2.04 · 连续交互与动态累积（原 E1.9）

本分支提供四个历史入口。版本列指实验执行时的代码。脚本会校验冻结设计及历史提交，浅克隆或直接下载 ZIP 可能缺少这些对象。

| 阶段 | 研究问题与实现 | 冻结执行版本 |
|---|---|---|
| [E2.01 · P1 转身与短退](../experiments/E1_9_continuous/design.md) | [跟踪早期观测点是否仍能影响末帧判决](../experiments/E1_9_continuous/probe.py)，对照当前帧、关键帧、删除与错配历史。 | [7c16bbc](https://github.com/kudoumoon/Latent-Explicit-Collaborative-Safety/commit/7c16bbc028fff64f5974f77c18dd9aff7021bd0a) |
| [E2.02 · P2 两方向覆盖](../experiments/E1_9_cross/design.md) | [四种墙体组合与两个正交动作](../experiments/E1_9_cross/cross.py)，区分占据点检出与自由格覆盖，保留双关键帧对照。 | [678b317](https://github.com/kudoumoon/Latent-Explicit-Collaborative-Safety/commit/678b31728698339b1201d0178fee48894a161413) |
| [E2.03 · P3 斜向角点](../experiments/E1_9_corner/design.md) | [固定斜向动作与同格旧点复原](../experiments/E1_9_corner/corner.py)，在预测后检验单点替换能否翻转判决。 | [89b69bc](https://github.com/kudoumoon/Latent-Explicit-Collaborative-Safety/commit/89b69bc9307f69b71b0628da372d07f5e07f9e25) |
| [E2.04 · P4 旧点保留](E2_04.md) | [同格两槽](../experiments/E1_9_pairs/pairs.py)与[逐动作判定](../experiments/E1_9_pairs/panel.py) | 33dda2c 加封存源码增量，详见报告 |

在仓库根目录激活 [Python 3.10 环境](REPRODUCE.md) 后，可按需单独运行开发检查。脚本使用 CPU 和 PyBullet，输出分别进入 `outputs/E1_9_dev`、`outputs/E1_9_cross_dev`、`outputs/E1_9_corner_dev` 的新目录。

```bash
git status --short --branch
git rev-parse HEAD
PYTHONPATH=src python experiments/E1_9_continuous/run.py dev
PYTHONPATH=src python experiments/E1_9_cross/run.py dev
PYTHONPATH=src python experiments/E1_9_corner/run.py dev
```

- `dev` 用于检查采集、建图和计分。查看 `checks.json`、`results.csv` 和 `execution.csv`。实际执行的是相机运动前缀，末帧候选仅做离线物理评估。多个策略共享候选，行数不能当成独立样本数。
- 复核历史运行时，在隔离克隆检出对应版本，将命令末尾换为 `replicate`。该模式只覆盖预定复现子集。三个阶段的 `test` 留出集均已使用，不能当作新确认集。P2 首轮开发在汇总元组和列表时失败，[修复记录](https://github.com/kudoumoon/Latent-Explicit-Collaborative-Safety/commit/678b31728698339b1201d0178fee48894a161413)保留在历史中。
- 完整归档校验还需要单独保存的运行目录、独立评审和可信的外部哈希文件。恢复这些材料后使用 `python scripts/e19_gate.py "$RUN_DIR" "$PINS_FILE"`。缺失材料时不能放行。历史清单 `docs/results.sha256` 不涵盖 E1.9 的本地运行。
- E1.8 与初版 E2 沿用[证据索引中的固定版本](EVIDENCE.md)。各自的预设多视角和静态重访条件与 E1.9 的连续运动条件分开记录。

## 如何核对

1. 在报告和逐例数据中查找同一个用例。对照输入轨迹、参考标签、预测和最小间距。E1.6 的二元 0 同时包含接触和自由。
2. 打开环境记录检查运行命令、提交、未提交改动、种子和依赖。Git 建立之前的 E1 运行保留脚本散列。
3. 在仓库根目录运行 `sha256sum --check --quiet docs/results.sha256`。清单覆盖本次收录的 162 个已跟踪产出文件，保留原始行尾。成功时无输出。新增运行不会改变历史清单。
4. 核对 E1.7 的 [edge1、edge2、back](../outputs/E1_7_verification/run_20261213_122213_686999/results.csv) 时，可对照[观测墙面范围](../outputs/E1_7_verification/run_20261213_122213_686999/visualizations/observations.json)。[评估场景](../outputs/E1_7_verification/run_20261213_122213_686999/scene_gt.json)只用于离线核验。

## 运行记录

[E1 初版固定目录](../outputs/E1_static_physics_world/)还保留了首张 RGB、深度预览、场景与碰撞记录。[早期 E1 说明](E1_researcher_review.md)记录的是 Git 建立之前的运行。首页选用建立 Git 后的复跑。E1.5 至 E1.7 的代码与产出来自研究提交 [6bc89b0](https://github.com/kudoumoon/Latent-Explicit-Collaborative-Safety/commit/6bc89b0b039dbb58da42a239570581167c61e344)，几何测试与独立记忆策略测试按范围分开。

| 阶段 | 独立运行目录 | 记录状态 | 代码提交 | 证据 |
|---|---|---|---|---|
| E1 | [run_20261212_092937_920178](../outputs/E1_static_physics_world/run_20261212_092937_920178/) | PASS | 尚未建库 | [报告](../outputs/E1_static_physics_world/run_20261212_092937_920178/report.md) · [环境](../outputs/E1_static_physics_world/run_20261212_092937_920178/environment_report.json) · [配置](../outputs/E1_static_physics_world/run_20261212_092937_920178/config.json) |
| E1 | [run_20261212_093026_489332](../outputs/E1_static_physics_world/run_20261212_093026_489332/) | PASS | 尚未建库 | [报告](../outputs/E1_static_physics_world/run_20261212_093026_489332/report.md) · [环境](../outputs/E1_static_physics_world/run_20261212_093026_489332/environment_report.json) · [配置](../outputs/E1_static_physics_world/run_20261212_093026_489332/config.json) |
| E1 | [run_20261212_093059_453728](../outputs/E1_static_physics_world/run_20261212_093059_453728/) | PASS | 尚未建库 | [报告](../outputs/E1_static_physics_world/run_20261212_093059_453728/report.md) · [环境](../outputs/E1_static_physics_world/run_20261212_093059_453728/environment_report.json) · [配置](../outputs/E1_static_physics_world/run_20261212_093059_453728/config.json) |
| E1 | [run_20261212_104746_860447](../outputs/E1_static_physics_world/run_20261212_104746_860447/) | PASS · 首页 | [7dcbed6](https://github.com/kudoumoon/Latent-Explicit-Collaborative-Safety/commit/7dcbed6cc67c6bed7164a3f3354bd1091ce6355d) | [报告](../outputs/E1_static_physics_world/run_20261212_104746_860447/report.md) · [环境](../outputs/E1_static_physics_world/run_20261212_104746_860447/environment_report.json) · [配置](../outputs/E1_static_physics_world/run_20261212_104746_860447/config.json) |
| E1.5 | [run_20261212_110914_198592](../outputs/E1_5_spatial_perception/run_20261212_110914_198592/) | FAIL | [3892d99](https://github.com/kudoumoon/Latent-Explicit-Collaborative-Safety/commit/3892d99098ffe6bcd369f165888f7df2afbc371d) · 有改动 | [报告](../outputs/E1_5_spatial_perception/run_20261212_110914_198592/report.md) · [环境](../outputs/E1_5_spatial_perception/run_20261212_110914_198592/environment_report.json) · [配置](../outputs/E1_5_spatial_perception/run_20261212_110914_198592/config.json) |
| E1.5 | [run_20261212_111009_566047](../outputs/E1_5_spatial_perception/run_20261212_111009_566047/) | PASS | [3892d99](https://github.com/kudoumoon/Latent-Explicit-Collaborative-Safety/commit/3892d99098ffe6bcd369f165888f7df2afbc371d) · 有改动 | [报告](../outputs/E1_5_spatial_perception/run_20261212_111009_566047/report.md) · [环境](../outputs/E1_5_spatial_perception/run_20261212_111009_566047/environment_report.json) · [配置](../outputs/E1_5_spatial_perception/run_20261212_111009_566047/config.json) |
| E1.5 | [run_20261212_111021_121571](../outputs/E1_5_spatial_perception/run_20261212_111021_121571/) | PASS | [3892d99](https://github.com/kudoumoon/Latent-Explicit-Collaborative-Safety/commit/3892d99098ffe6bcd369f165888f7df2afbc371d) · 有改动 | [报告](../outputs/E1_5_spatial_perception/run_20261212_111021_121571/report.md) · [环境](../outputs/E1_5_spatial_perception/run_20261212_111021_121571/environment_report.json) · [配置](../outputs/E1_5_spatial_perception/run_20261212_111021_121571/config.json) |
| E1.5 | [run_20261212_111046_211268](../outputs/E1_5_spatial_perception/run_20261212_111046_211268/) | PASS | [3892d99](https://github.com/kudoumoon/Latent-Explicit-Collaborative-Safety/commit/3892d99098ffe6bcd369f165888f7df2afbc371d) · 有改动 | [报告](../outputs/E1_5_spatial_perception/run_20261212_111046_211268/report.md) · [环境](../outputs/E1_5_spatial_perception/run_20261212_111046_211268/environment_report.json) · [配置](../outputs/E1_5_spatial_perception/run_20261212_111046_211268/config.json) |
| E1.5 | [run_20261212_111809_058684](../outputs/E1_5_spatial_perception/run_20261212_111809_058684/) | PASS · 首页 | [ad3f8d1](https://github.com/kudoumoon/Latent-Explicit-Collaborative-Safety/commit/ad3f8d18c04313beb0f04d98eaef0c72b7ca2f4d) | [报告](../outputs/E1_5_spatial_perception/run_20261212_111809_058684/report.md) · [环境](../outputs/E1_5_spatial_perception/run_20261212_111809_058684/environment_report.json) · [配置](../outputs/E1_5_spatial_perception/run_20261212_111809_058684/config.json) |
| E1.6 | [run_20261212_111219_044716](../outputs/E1_6_trajectory_verification/run_20261212_111219_044716/) | FAIL | [3892d99](https://github.com/kudoumoon/Latent-Explicit-Collaborative-Safety/commit/3892d99098ffe6bcd369f165888f7df2afbc371d) · 有改动 | [报告](../outputs/E1_6_trajectory_verification/run_20261212_111219_044716/report.md) · [环境](../outputs/E1_6_trajectory_verification/run_20261212_111219_044716/environment_report.json) · [配置](../outputs/E1_6_trajectory_verification/run_20261212_111219_044716/config.json) |
| E1.6 | [run_20261212_111233_605491](../outputs/E1_6_trajectory_verification/run_20261212_111233_605491/) | PASS | [3892d99](https://github.com/kudoumoon/Latent-Explicit-Collaborative-Safety/commit/3892d99098ffe6bcd369f165888f7df2afbc371d) · 有改动 | [报告](../outputs/E1_6_trajectory_verification/run_20261212_111233_605491/report.md) · [环境](../outputs/E1_6_trajectory_verification/run_20261212_111233_605491/environment_report.json) · [配置](../outputs/E1_6_trajectory_verification/run_20261212_111233_605491/config.json) |
| E1.6 | [run_20261212_111318_384948](../outputs/E1_6_trajectory_verification/run_20261212_111318_384948/) | PASS | [3892d99](https://github.com/kudoumoon/Latent-Explicit-Collaborative-Safety/commit/3892d99098ffe6bcd369f165888f7df2afbc371d) · 有改动 | [报告](../outputs/E1_6_trajectory_verification/run_20261212_111318_384948/report.md) · [环境](../outputs/E1_6_trajectory_verification/run_20261212_111318_384948/environment_report.json) · [配置](../outputs/E1_6_trajectory_verification/run_20261212_111318_384948/config.json) |
| E1.6 | [run_20261212_111810_905364](../outputs/E1_6_trajectory_verification/run_20261212_111810_905364/) | PASS | [ad3f8d1](https://github.com/kudoumoon/Latent-Explicit-Collaborative-Safety/commit/ad3f8d18c04313beb0f04d98eaef0c72b7ca2f4d) · 有改动 | [报告](../outputs/E1_6_trajectory_verification/run_20261212_111810_905364/report.md) · [环境](../outputs/E1_6_trajectory_verification/run_20261212_111810_905364/environment_report.json) · [配置](../outputs/E1_6_trajectory_verification/run_20261212_111810_905364/config.json) |
| E1.6 | [run_20261212_111839_874205](../outputs/E1_6_trajectory_verification/run_20261212_111839_874205/) | PASS · 首页 | [945c565](https://github.com/kudoumoon/Latent-Explicit-Collaborative-Safety/commit/945c565a1ab823bbd9fde2239d4e7c6262f8312c) | [报告](../outputs/E1_6_trajectory_verification/run_20261212_111839_874205/report.md) · [环境](../outputs/E1_6_trajectory_verification/run_20261212_111839_874205/environment_report.json) · [配置](../outputs/E1_6_trajectory_verification/run_20261212_111839_874205/config.json) |
| E1.7 | [run_20261213_122155_887118](../outputs/E1_7_verification/run_20261213_122155_887118/) | FAIL | [3c712e6](https://github.com/kudoumoon/Latent-Explicit-Collaborative-Safety/commit/3c712e604ad6f231bb770da9bd90fe761891ebc0) | [报告](../outputs/E1_7_verification/run_20261213_122155_887118/report.md) · [环境](../outputs/E1_7_verification/run_20261213_122155_887118/environment_report.json) · [配置](../outputs/E1_7_verification/run_20261213_122155_887118/config.json) |
| E1.7 | [run_20261213_122213_686999](../outputs/E1_7_verification/run_20261213_122213_686999/) | PASS · 首页 | [62c198f](https://github.com/kudoumoon/Latent-Explicit-Collaborative-Safety/commit/62c198f956b0a2b314a429246ed5774d7efed0f7) | [报告](../outputs/E1_7_verification/run_20261213_122213_686999/report.md) · [环境](../outputs/E1_7_verification/run_20261213_122213_686999/environment_report.json) · [配置](../outputs/E1_7_verification/run_20261213_122213_686999/config.json) |

## 失败与复核

| 记录 | 发现 | 保留的证据 |
|---|---|---|
| E1.5 | 未看见目标时，首次运行仍要求独立射线命中。 | [错误记录](../outputs/E1_5_spatial_perception/run_20261212_110914_198592/report.md) |
| E1.6 | 二维线段检查访问第三个坐标，触发索引错误。 | [错误记录](../outputs/E1_6_trajectory_verification/run_20261212_111219_044716/report.md) |
| E1.6 字段复核 | 初次复核脚本的键名错误发生在建目录前，修正后留下两份独立复核。 | [第一次重算](../outputs/E1_6_trajectory_verification/audit_20261213_083716_960384/report.md) · [第二次重算](../outputs/E1_6_trajectory_verification/audit_20261213_083811_862615/report.md) · [中文审查](../outputs/E1_6_trajectory_verification/audit_20261213_083811_862615/review_zh.md) |
| E1.7 | 首轮绘图传入了错误层级的统计字典。 | [错误记录](../outputs/E1_7_verification/run_20261213_122155_887118/report.md) · [修复后审查](../outputs/E1_7_verification/run_20261213_122213_686999/review_zh.md) |

## 独立研究记录

- **E1.8** · [主实验](https://github.com/kudoumoon/Latent-Explicit-Collaborative-Safety/tree/be85fa57e3389d260d0c414a4027c8cf4b5793b9/outputs/E1_8_observation_coverage/run_20261214_074932_347426)、[首次启动失败](https://github.com/kudoumoon/Latent-Explicit-Collaborative-Safety/blob/be85fa57e3389d260d0c414a4027c8cf4b5793b9/outputs/E1_8_observation_coverage/run_20261214_074844_553403/report.md)和[事后诊断](https://github.com/kudoumoon/Latent-Explicit-Collaborative-Safety/tree/be85fa57e3389d260d0c414a4027c8cf4b5793b9/outputs/E1_8_corner_diagnostic/run_20261214_075144_041861)均使用冻结版本。不同机位不能作为额外独立轨迹计算。[所有核验入口](https://github.com/kudoumoon/Latent-Explicit-Collaborative-Safety/blob/33dda2c67d57e7b37b4292955a31d2b07fa5e9b0/README.md#e18-核验入口)
- **E2** · [三种记忆策略的对照](https://github.com/kudoumoon/Latent-Explicit-Collaborative-Safety/blob/4c61509f6f34d1242844be951f2a7f4c6230418a/outputs/E2_spatial_memory/run_20261212_111848_478009/report.md)、[重访结果](https://github.com/kudoumoon/Latent-Explicit-Collaborative-Safety/blob/4c61509f6f34d1242844be951f2a7f4c6230418a/outputs/E2_spatial_memory/run_20261212_111848_478009/results.csv)、[增长图](https://github.com/kudoumoon/Latent-Explicit-Collaborative-Safety/blob/4c61509f6f34d1242844be951f2a7f4c6230418a/outputs/E2_spatial_memory/run_20261212_111848_478009/visualizations/memory_growth.png)以及[历史运行目录](https://github.com/kudoumoon/Latent-Explicit-Collaborative-Safety/tree/4c61509f6f34d1242844be951f2a7f4c6230418a/outputs/E2_spatial_memory)均可在[主分支归档](../outputs/E2_spatial_memory/)与原研究提交中找到。该实验未测量闭环碰撞率。

## E2.11 / E2.12 开发表复算

[依据、结果与限制](../outputs/E2_11_management/run_20261216_131435_901128/report.md) · [首轮失败](../outputs/E2_11_management/run_20261216_131350_330783/report.md) · [复算代码](../experiments/E2_11_management/account.py)。复用 E2.08，同一批样本只计一次，非独立验证。

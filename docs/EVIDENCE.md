# LECS 实验证据索引

> 本页主要覆盖 E1、E2 与早期 E4。后续的逐轮实验、审查和失败记录见[研究历程](HISTORY.md)，主实验准备见[论文证据地图](PAPER.md)。

[项目首页](../README.md) · [研究总览](RESEARCH_OVERVIEW.md) · [复算步骤](REPRODUCE.md) · [早期完整记录](experiments.md)

读每条结论时先确认三个条件。样本来自开发集还是留出集？候选只做查询还是实际执行？分母是轨迹、布局、终点还是查询？不同阶段的动作难度和计数单位不同，表格按问题组织，不能按时间顺序比较绝对分数。

## E4　DiT 中间状态

[完整的 v1 探索与失败记录](../E4%20v1/README.md) · [v2 新设计](E4_V2.md)

[E4.01 · 历史写入与提案查询](../E4%20v1/outputs/E4_01_dit/run_20261217_075947_674762/report.md)　仅接入与敏感性检查。1 条回放，2 个时刻，其中 1 个有历史。

## 资料版本

| 用途 | 固定入口 | 如何读 |
|---|---|---|
| 几何工具、原始运行与安装说明 | [早期首页 33dda2c](https://github.com/kudoumoon/Latent-Explicit-Collaborative-Safety/blob/33dda2c67d57e7b37b4292955a31d2b07fa5e9b0/README.md) · [清单](results.sha256) | 保存 E1.8 的逐项链接、早期命令与故障说明 |
| 可复用的空间记忆基准 | [V1](https://github.com/kudoumoon/Latent-Explicit-Collaborative-Safety/blob/9191bb76e8de23edfe53d642f826eecff0d99cec/docs/E2_memory_v1.md) · [决策表](https://github.com/kudoumoon/Latent-Explicit-Collaborative-Safety/blob/9191bb76e8de23edfe53d642f826eecff0d99cec/docs/E2_memory_decisions.md) | 固定球、距离排序、表面与空闲两类记录 |
| 后续研究方案 | [V2](https://github.com/kudoumoon/Latent-Explicit-Collaborative-Safety/blob/9191bb76e8de23edfe53d642f826eecff0d99cec/docs/E2_14_memory.md) · [V3][spec] · [实现][code] | V3 是内部候选，V1 仍为工程基线 |
| 完整 E2 快照 | [研究代码与输出 9191bb7][snapshot] · [历史编号](https://github.com/kudoumoon/Latent-Explicit-Collaborative-Safety/blob/9191bb76e8de23edfe53d642f826eecff0d99cec/docs/experiments.md#numbering) | 引用固定版本。具体采集提交见各次运行的环境与哈希清单 |

## E1　为什么检查整条轨迹？

| 阶段 | 证据 | 发现与限制 |
|---|---|---|
| 静态物理世界 | [检查表](../outputs/E1_static_physics_world/run_20261212_104746_860447/checks.json) · [采样敏感性](../outputs/E1_static_physics_world/run_20261212_104746_860447/collision/sampling_sensitivity.png) | 1 m 间隔采样会跨过 4 cm 薄墙 |
| E1.5 空间感知 | [报告](../outputs/E1_5_spatial_perception/run_20261212_111809_058684/report.md) · [范围对照](../outputs/E1_5_spatial_perception/run_20261212_111809_058684/visualizations/selection.png) | 首帧以轴向深度代替 4 m 欧氏半径，多留下 165 个球外点 |
| E1.6 轨迹核对 | [审查](../outputs/E1_6_trajectory_verification/audit_20261213_083811_862615/review_zh.md) · [逐例](../outputs/E1_6_trajectory_verification/audit_20261213_083811_862615/comparison.csv) | 8 例中有 3 例穿透，终点检查漏掉全部 3 例 |
| E1.7 Sweep | [审查](../outputs/E1_7_verification/run_20261213_122213_686999/review_zh.md) · [逐例](../outputs/E1_7_verification/run_20261213_122213_686999/results.csv) | 36 例中，Sweep 漏放 3/20 次穿透、误拒 2/16 次非穿透 |
| E1.8 观测覆盖 | [独立版本](https://github.com/kudoumoon/Latent-Explicit-Collaborative-Safety/blob/be85fa57e3389d260d0c414a4027c8cf4b5793b9/docs/E1_8_review_zh.md) · [全部入口](https://github.com/kudoumoon/Latent-Explicit-Collaborative-Safety/blob/33dda2c67d57e7b37b4292955a31d2b07fa5e9b0/README.md#e18-核验入口) | 中心机位裁剪方案在新增 50 例中仍漏放 6/20 次穿透。预设机位不能替代连续运动 |

## E2　哪些观察应写入、保留或淘汰？

E1.9 是连续交互系列的旧名。P1 至 P4 按主问题对应 E2.01 至 E2.04。保留原路径以便核对历史哈希。

| 编号与入口 | 解决的问题 | 对后续选择的影响 |
|---|---|---|
| [E2.00 早期策略](https://github.com/kudoumoon/Latent-Explicit-Collaborative-Safety/blob/4c61509f6f34d1242844be951f2a7f4c6230418a/docs/external_geometry_stage1_review.md) | 离域后的记录如何处理？ | 全量保留仅作历史存档。轻量索引命中仍需重新核验 |
| [E2.01–03 转身、交叉与墙角](experiments.md#e19) | 连续历史能改变离视后的动作判断吗？ | 正交场景中固定双帧对照同效，墙角仍可能失效 |
| [E2.04 同格取舍](https://github.com/kudoumoon/Latent-Explicit-Collaborative-Safety/blob/9191bb76e8de23edfe53d642f826eecff0d99cec/docs/E2_04.md) | 同一体素的不同观测能否互换？ | 补救事件只支持局部解释 |
| [E2.05 写入](https://github.com/kudoumoon/Latent-Explicit-Collaborative-Safety/blob/9191bb76e8de23edfe53d642f826eecff0d99cec/docs/E2_05_W1.md) · [淘汰](https://github.com/kudoumoon/Latent-Explicit-Collaborative-Safety/blob/9191bb76e8de23edfe53d642f826eecff0d99cec/docs/E2_05_K1.md) · [改向](https://github.com/kudoumoon/Latent-Explicit-Collaborative-Safety/blob/9191bb76e8de23edfe53d642f826eecff0d99cec/docs/E2_05_G1.md) | 记录是在观察时漏写，还是转身之前被删？ | 分开追踪写入、淘汰和意图改变，保留增益与漏放之间的取舍 |
| [E2.06 范围与代表点](https://github.com/kudoumoon/Latent-Explicit-Collaborative-Safety/blob/9191bb76e8de23edfe53d642f826eecff0d99cec/docs/E2_06_selection.md) · [方位勘误](https://github.com/kudoumoon/Latent-Explicit-Collaborative-Safety/blob/9191bb76e8de23edfe53d642f826eecff0d99cec/docs/E2_06_correction.md) | 给同格旧点留位置有帮助吗？ | 400 个擦边危险候选中，最新点漏放 163 次，补较远旧点漏放 124 次。该子集不能代表全量 |
| [E2.07 归因](https://github.com/kudoumoon/Latent-Explicit-Collaborative-Safety/blob/9191bb76e8de23edfe53d642f826eecff0d99cec/outputs/E2_07_attribution/run_20261215_195540_diag/report.md) · [E2.08 开发筛选](https://github.com/kudoumoon/Latent-Explicit-Collaborative-Safety/blob/9191bb76e8de23edfe53d642f826eecff0d99cec/outputs/E2_08_screen/run_20261215_200410_766536/report.md) | 信息在采样时已经不足，还是后来丢失？ | 旧数据复算与新开发布局分开解释，保留不同预算下的结论反转 |
| [E2.09 留出审查](https://github.com/kudoumoon/Latent-Explicit-Collaborative-Safety/blob/9191bb76e8de23edfe53d642f826eecff0d99cec/outputs/E2_09_verify/run_20261215_201505_275972/reviews/round_01/ICML_REVIEW.md) · [E2.10 留出审查](https://github.com/kudoumoon/Latent-Explicit-Collaborative-Safety/blob/9191bb76e8de23edfe53d642f826eecff0d99cec/outputs/E2_10_action/run_20261215_202526_629748/reviews/round_01/ICML_REVIEW.md) | 额外记录与动作排序能否稳定获益？ | 归档证据通过复核，两个预设优势命题均遇反例。保留负结果，留出样本不再用于新确认 |
| [E2.11–12 开发表复算](https://github.com/kudoumoon/Latent-Explicit-Collaborative-Safety/blob/9191bb76e8de23edfe53d642f826eecff0d99cec/outputs/E2_11_management/run_20261216_131435_901128/report.md) | 扩大写入而保持原保留域有什么作用？ | 952 个候选判断未变，说明新增记录可能当步被裁掉。这是事后复算 |
| [E2.13 记忆与动作许可](https://github.com/kudoumoon/Latent-Explicit-Collaborative-Safety/blob/9191bb76e8de23edfe53d642f826eecff0d99cec/docs/E2_13_route_A.md) · [压缩反例](https://github.com/kudoumoon/Latent-Explicit-Collaborative-Safety/blob/9191bb76e8de23edfe53d642f826eecff0d99cec/outputs/E2_13_compression/run_20261216_141522_489898/report.md) | 补齐空闲支持能否独立证明安全？ | 失去表面见证后，单纯补齐空闲格可能把危险暂缓变成放行 |
| [E2.14-D01](https://github.com/kudoumoon/Latent-Explicit-Collaborative-Safety/blob/9191bb76e8de23edfe53d642f826eecff0d99cec/outputs/E2_14_witness/run_20261216_163420_487729/report.md) · [D02](https://github.com/kudoumoon/Latent-Explicit-Collaborative-Safety/blob/9191bb76e8de23edfe53d642f826eecff0d99cec/outputs/E2_14_band/run_20261216_164122_475182/report.md) | 哪些高度的空闲格需要跨帧保存？ | 七层编码、4 B 稀疏编码和固定球在主面板均正确区分 24/24 对墙与开口 |
| [E2.15-D01][d01] · [D02][d02] | 同一预算该保留哪些表面，如何共享空闲来源？ | 对称方案未胜过 XY。新面板中，单侧方案未证实优于列优先，通用压缩占用更少 |

## E2.15　从结论回到逐例数据

| 轮次 | 预案与审查 | 输入与原始表 | 汇总 |
|---|---|---|---|
| D01 | [设计](https://github.com/kudoumoon/Latent-Explicit-Collaborative-Safety/blob/9191bb76e8de23edfe53d642f826eecff0d99cec/outputs/E2_15_cover/run_20261216_174937_748217/design.md) · [预审](https://github.com/kudoumoon/Latent-Explicit-Collaborative-Safety/blob/9191bb76e8de23edfe53d642f826eecff0d99cec/outputs/E2_15_cover/run_20261216_174937_748217/review.md) | [场景](https://github.com/kudoumoon/Latent-Explicit-Collaborative-Safety/blob/9191bb76e8de23edfe53d642f826eecff0d99cec/outputs/E2_15_cover/run_20261216_174937_748217/inputs.json) · [判决](https://github.com/kudoumoon/Latent-Explicit-Collaborative-Safety/blob/9191bb76e8de23edfe53d642f826eecff0d99cec/outputs/E2_15_cover/run_20261216_174937_748217/results.csv) · [更新](https://github.com/kudoumoon/Latent-Explicit-Collaborative-Safety/blob/9191bb76e8de23edfe53d642f826eecff0d99cec/outputs/E2_15_cover/run_20261216_174937_748217/events.csv) | [统计](https://github.com/kudoumoon/Latent-Explicit-Collaborative-Safety/blob/9191bb76e8de23edfe53d642f826eecff0d99cec/outputs/E2_15_cover/run_20261216_174937_748217/summary.json) · [报告][d01] |
| D02 | [设计][design] · [预审](https://github.com/kudoumoon/Latent-Explicit-Collaborative-Safety/blob/9191bb76e8de23edfe53d642f826eecff0d99cec/outputs/E2_15_directed/run_20261216_175600_247659/review.md) | [场景](https://github.com/kudoumoon/Latent-Explicit-Collaborative-Safety/blob/9191bb76e8de23edfe53d642f826eecff0d99cec/outputs/E2_15_directed/run_20261216_175600_247659/inputs.json) · [判决][data] · [更新](https://github.com/kudoumoon/Latent-Explicit-Collaborative-Safety/blob/9191bb76e8de23edfe53d642f826eecff0d99cec/outputs/E2_15_directed/run_20261216_175600_247659/events.csv) | [统计](https://github.com/kudoumoon/Latent-Explicit-Collaborative-Safety/blob/9191bb76e8de23edfe53d642f826eecff0d99cec/outputs/E2_15_directed/run_20261216_175600_247659/summary.json) · [报告][d02] |

**保留的故障记录**　[早期运行失败](experiments.md) · [E2.11–12 缺失间隙解析失败](https://github.com/kudoumoon/Latent-Explicit-Collaborative-Safety/blob/9191bb76e8de23edfe53d642f826eecff0d99cec/outputs/E2_11_management/run_20261216_131350_330783/report.md) · [E2.15 环境记录失败](https://github.com/kudoumoon/Latent-Explicit-Collaborative-Safety/blob/9191bb76e8de23edfe53d642f826eecff0d99cec/outputs/E2_15_cover/run_20261216_174919_702127/failure.md)。后者在采集前退出，单列保留，没有计入两轮结果。

**尚无对应结论**　E3 长时闭环、E4 的长期主动读取和 E5 显隐协同属于[后续研究问题](RESEARCH_PLAN.md)。本索引不把主干部署、特征形状检查或预设场景判决当作这些问题的实验结果。

[snapshot]: https://github.com/kudoumoon/Latent-Explicit-Collaborative-Safety/tree/9191bb76e8de23edfe53d642f826eecff0d99cec
[spec]: https://github.com/kudoumoon/Latent-Explicit-Collaborative-Safety/blob/9191bb76e8de23edfe53d642f826eecff0d99cec/docs/E2_15_V3.md
[code]: https://github.com/kudoumoon/Latent-Explicit-Collaborative-Safety/blob/9191bb76e8de23edfe53d642f826eecff0d99cec/src/wms/directed.py
[d01]: https://github.com/kudoumoon/Latent-Explicit-Collaborative-Safety/blob/9191bb76e8de23edfe53d642f826eecff0d99cec/outputs/E2_15_cover/run_20261216_174937_748217/report.md
[d02]: https://github.com/kudoumoon/Latent-Explicit-Collaborative-Safety/blob/9191bb76e8de23edfe53d642f826eecff0d99cec/outputs/E2_15_directed/run_20261216_175600_247659/report.md
[data]: https://github.com/kudoumoon/Latent-Explicit-Collaborative-Safety/blob/9191bb76e8de23edfe53d642f826eecff0d99cec/outputs/E2_15_directed/run_20261216_175600_247659/results.csv
[design]: https://github.com/kudoumoon/Latent-Explicit-Collaborative-Safety/blob/9191bb76e8de23edfe53d642f826eecff0d99cec/experiments/E2_15_directed/design.md

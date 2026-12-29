# 分支与历史快照

[research/lecs-cpu-study](cpu_study/README.md) 从 `cd185c6` 分出，只开展 CPU 研究开发与复核。下表保留此前快照。

[项目首页](../README.md) · [实验编号](experiments.md#numbering) · [E4 v1 归档](../E4%20v1/README.md) · [E4.68-G 首轮审查](goal/E4_68G/audit.md)

**2026-12-30 整理时，实验暂停。** `main` 是统一阅读入口。开发分支 `research/e4-v2` 暂停在 `3a5baca`，进度见 [E4.68-G 首轮报告](goal/E4_68G/README.md)。本次合并保留失败、反例与待核验项，未批准替换冻结基线、重跑留出或进入下一阶段。

以下列出整理前的 28 个远端分支。快照链接固定到当时的完整提交号。分支名中的实验编号有时只对应起始任务。

## 主线与开发

| 分支 | 固定快照 | 阶段与用途 |
|---|---|---|
| `main` | [`5fe5727a5e`](https://github.com/kudoumoon/Latent-Explicit-Collaborative-Safety/tree/5fe5727a5ec9d6fca51037f466a49ce3271c4a52) | 整理前的主线，已收录 E1、E2 与双语研究总览 |
| `research/e4-v2` | [`3a5baca332`](https://github.com/kudoumoon/Latent-Explicit-Collaborative-Safety/tree/3a5baca3323f1818703a45aa740b1b5db5659f47) | [E4.27 起](E4_V2.md)研究动作条件下的显隐协同，至 E4.68-G 历史物证与风险判断 |

## 早期几何、空间记忆与文档

以下 11 个分支已在整理前进入 `main`。当时的核验范围见[首次合并审查](INTEGRATION_REVIEW.md)。

| 分支 | 固定快照 | 阶段与用途 |
|---|---|---|
| `feature/external-geometry-stage1` | [`4c61509f6f`](https://github.com/kudoumoon/Latent-Explicit-Collaborative-Safety/tree/4c61509f6f34d1242844be951f2a7f4c6230418a) | 早期外部几何与初版 E2 三策略回放 |
| `feature/e1.7-verification` | [`6bc89b0b03`](https://github.com/kudoumoon/Latent-Explicit-Collaborative-Safety/tree/6bc89b0b039dbb58da42a239570581167c61e344) | E1.7 轨迹验证、Sweep 选型与高速样本计数修正 |
| `feature/e1.8-observation-coverage` | [`be7fbe3cfd`](https://github.com/kudoumoon/Latent-Explicit-Collaborative-Safety/tree/be7fbe3cfdd0d8e2bdcf1eb350a476914eaaf44a) | [E1.8 预设视角与墙角覆盖诊断](E1_8_review_zh.md) |
| `research/e1.9-continuous` | [`7eb0c01d1c`](https://github.com/kudoumoon/Latent-Explicit-Collaborative-Safety/tree/7eb0c01d1c590cba4855defdbf32da5f2fdd819d) | 连续观测与累积，P1–P3 后归入 E2.01–03 |
| `research/e2-04-memory` | [`ae451331e7`](https://github.com/kudoumoon/Latent-Explicit-Collaborative-Safety/tree/ae451331e758942cce9ad6b5a931d161c838cc44) | [E2.04 同格记忆与配对对照](E2_04.md) |
| `research/e2-05-movement-write` | [`6ad350eece`](https://github.com/kudoumoon/Latent-Explicit-Collaborative-Safety/tree/6ad350eece348848a384ee83bc32a5acd92f7659) | [E2.05 候选运动、写入与保留](E2_05.md) |
| `research/e2-06-write-range` | [`3b5b653ac1`](https://github.com/kudoumoon/Latent-Explicit-Collaborative-Safety/tree/3b5b653ac1b79a0d32e88c58c7bcd53bed3d96ef) | E2.06 写入范围与同格更新，保留 R1、R2 |
| `research/e2-memory-v1` | [`b9087fb0f7`](https://github.com/kudoumoon/Latent-Explicit-Collaborative-Safety/tree/b9087fb0f7c19e9871de684b2d6abfd2c565c600) | E2.07–10 与[空间记忆 V1 基线](E2_memory_v1.md) |
| `research/e2-13-delayed` | [`71b0ebeb31`](https://github.com/kudoumoon/Latent-Explicit-Collaborative-Safety/tree/71b0ebeb31df1ffca5eaef6dffc41f8d3a0cfb40) | E2.11–14 归档复算、延迟查询与有限记忆诊断 |
| `research/e2-15-body-metric` | [`9191bb76e8`](https://github.com/kudoumoon/Latent-Explicit-Collaborative-Safety/tree/9191bb76e8de23edfe53d642f826eecff0d99cec) | E2.15 身体尺度、方向度量与 [V3 方案](E2_15_V3.md) |
| `docs/lecs-research-atlas` | [`076e1cacba`](https://github.com/kudoumoon/Latent-Explicit-Collaborative-Safety/tree/076e1cacba98f44a7ba123a4e3e048c19b54fbb1) | 双语导读、研究总览、图表与复算说明 |

## E4 v1 探索分支

[逐次报告与退出码](../E4%20v1/README.md)涵盖这 15 个分支。E4.19、E4.22 是并行分支，其余 13 个分支的末次提交均在 E4 v2 历史中。

| 分支 | 固定快照 | 阶段与用途 |
|---|---|---|
| `research/e4-01-dit` | [`514d3d74ac`](https://github.com/kudoumoon/Latent-Explicit-Collaborative-Safety/tree/514d3d74ac9d6455921874962b6a16a4e1e4e758) | E4.01 DiT 隐藏状态读取、历史交换与首次写盘失败 |
| `research/e4-02-history` | [`bcdff2fccb`](https://github.com/kudoumoon/Latent-Explicit-Collaborative-Safety/tree/bcdff2fccb0e34ef0a9649ab773d6bf8d0150f7f) | E4.02–03 离视历史、动作干预与旋转预测 |
| `research/e4-04-range` | [`d2f5a3a526`](https://github.com/kudoumoon/Latent-Explicit-Collaborative-Safety/tree/d2f5a3a526e26d45119af604655ddfd903e5685c) | E4.04–08 移动距离、几何误差、历史缓存与检索 |
| `research/e4-09-validity` | [`a98c2c58be`](https://github.com/kudoumoon/Latent-Explicit-Collaborative-Safety/tree/a98c2c58be8f219851fba290284e6ffcd97730a9) | E4.09–13 空闲记录时效、时序干预与遮挡关联 |
| `research/e4-14-association` | [`716966b54e`](https://github.com/kudoumoon/Latent-Explicit-Collaborative-Safety/tree/716966b54e12ee9a0f732c8e40fb6fe94d2b705b) | E4.14–16 材质关联、重访方向与到达时刻 |
| `research/e4-17-trajectory` | [`12506badd8`](https://github.com/kudoumoon/Latent-Explicit-Collaborative-Safety/tree/12506badd88c9eea0a896a1d32225886b5247360) | E4.17 轨迹扫掠与未决动作 |
| `research/e4-18-denoise` | [`71fe721293`](https://github.com/kudoumoon/Latent-Explicit-Collaborative-Safety/tree/71fe721293967926a8356d9c0c031241f982618e) | E4.18 多步去噪与动作选择性检验失败 |
| `research/e4-19-frustum` | [`a0080f18e5`](https://github.com/kudoumoon/Latent-Explicit-Collaborative-Safety/tree/a0080f18e56ef8f7e0af46e9f033d3be611055e7) | [E4.19 全程离视核查](../E4%20v1/outputs/E4_19_frustum/run_20261217_123323_730057/report.md)，并行分支 |
| `research/e4-20-decision` | [`ff8aecc7b4`](https://github.com/kudoumoon/Latent-Explicit-Collaborative-Safety/tree/ff8aecc7b465d6fbf3327c80152c4aa194c35322) | E4.20 动态场景中的时间代价与安全覆盖 |
| `research/e4-21-lyon` | [`4885c02f0d`](https://github.com/kudoumoon/Latent-Explicit-Collaborative-Safety/tree/4885c02f0dedee11e79e6cdb21eeddf974658b35) | E4.21 里昂行人轨迹、朝向核验失败与位置容差 |
| `research/e4-22-keys` | [`ab280162be`](https://github.com/kudoumoon/Latent-Explicit-Collaborative-Safety/tree/ab280162bea15239f90650f57cedf31c462facb3) | [E4.22 历史键值联合与单项干预](../E4%20v1/outputs/E4_22_keys/run_20261217_133304_516258/report.md)，并行分支 |
| `research/e4-23-view` | [`1ba7f0afc3`](https://github.com/kudoumoon/Latent-Explicit-Collaborative-Safety/tree/1ba7f0afc3076c4e3fe6d94a832f3f537202d292) | E4.23 转头补测的覆盖上限与深度回放 |
| `research/e4-24-body` | [`edfd2bddbc`](https://github.com/kudoumoon/Latent-Explicit-Collaborative-Safety/tree/edfd2bddbcc4a97e4f35c24bf69b86fd55d2d685) | E4.24 已通过空间能提供的附加证据 |
| `research/e4-25-pairs` | [`f2377c4087`](https://github.com/kudoumoon/Latent-Explicit-Collaborative-Safety/tree/f2377c4087d7c1a8f5345fbf44de78061772d5c5) | E4.25 同进度候选筛选后的纠错机会 |
| `research/e4-26-remap` | [`399d619e8d`](https://github.com/kudoumoon/Latent-Explicit-Collaborative-Safety/tree/399d619e8d55b6826fd4d1376b8f096c76fb1d8b) | E4.26 遮挡后图像与位姿冲突，分支末次提交含计分程序 |

## 如何找回原版

| 标签 | 对应快照 |
|---|---|
| `baseline/v3-explicit` | [`9191bb76e8`](https://github.com/kudoumoon/Latent-Explicit-Collaborative-Safety/tree/9191bb76e8de23edfe53d642f826eecff0d99cec) 显式空间记忆 V3、D02 报告与逐例查看页 |
| `baseline/c17-reader` | [`0626b8e649`](https://github.com/kudoumoon/Latent-Explicit-Collaborative-Safety/tree/0626b8e6496b01e5016be43b5bcd69adea799b90) C17 双入口读出与单动作接口 |
| `archive/main-pre-e468g` | [`5fe5727a5e`](https://github.com/kudoumoon/Latent-Explicit-Collaborative-Safety/tree/5fe5727a5ec9d6fca51037f466a49ce3271c4a52) 整理前的 `main` |
| `archive/e4-v1-end` | [`9f051c4077`](https://github.com/kudoumoon/Latent-Explicit-Collaborative-Safety/tree/9f051c407708e630be3749f90eb776acccb8bf5a) E4 v1 移入子目录前，含两条并行分支的新增文件与 E4.26 未计分采集记录 |
| `research/e468-g-first-review` | [`3a5baca332`](https://github.com/kudoumoon/Latent-Explicit-Collaborative-Safety/tree/3a5baca3323f1818703a45aa740b1b5db5659f47) E4.68-G 首轮审查与末帧命中图分析 |

E4.19 新增的 15 个文件、E4.22 新增的 28 个文件，与 `E4 v1/` 下对应文件的 Git 对象和文件模式逐项一致。两条分支还各自修改过中英文首页与 `docs/experiments.md`。从 E4 v1 表中打开对应分支快照可读当时的原文。补入 E4.19 的 2 个提交和 E4.22 的 3 个提交后，[`3b428de840`](https://github.com/kudoumoon/Latent-Explicit-Collaborative-Safety/tree/3b428de84024cf020dae5eecabc81b86a4105f1b) 的文件树与 E4.68-G 首轮快照一致。

在仓库根目录核验归档，或用独立工作树查阅旧布局。新工作树使用未占用的目录，不切换当前分支。

```bash
(cd "E4 v1" && sha256sum --check --quiet archive.sha256)
git worktree add --detach ../lecs-e4-v1 9f051c407708e630be3749f90eb776acccb8bf5a
```

Git 快照只包含入库材料。私有输入、原始大数组与权重不在快照中。

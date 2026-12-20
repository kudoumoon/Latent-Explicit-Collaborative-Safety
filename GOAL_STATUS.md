# LECS 显隐协同选型进度

[项目全景](docs/goal/PROJECT_MAP.md) · [大型验证与工作量](docs/goal/VALIDATION.md) · [执行规范](LECS_Codex_Goal.md) · [证据矩阵](EVIDENCE_MATRIX.md) · [已结束作业](docs/goal/RUNS.md) · [调度 V3](docs/goal/GPU_SCHEDULER_V3.md) · [V3 证据](docs/V3_STATUS.md) · [E4 证据](docs/E4_27_29.md) · [封存失败](E4%20v1/docs/E4_DECISIONS.md) · [预审与接管](docs/goal/intake.md)

2026-12-20 21:22 UTC。研究分支 research/e4-v2。任务书 3dfc041，初始研究证据 9531804。何月涛授权内部独立审查后连续执行受控选型，不含主干长训、扩大费用、动用旧留出或合入 main。旧登记的 E2 状态不覆盖 E4。

[LingBot-World 2.0 第二主干](docs/goal/LINGBOT_V2.md)的代码与官方样例已静态核对。未下载权重，未执行推理。

**范围更新，2026-12-20 17:20 UTC。** 按负责人最新决定，仅完成既有 E4.50 的全量生成、解码、统计、独立审查和证据化决议，随后停止，等待负责人审核。[E4.51](docs/goal/E4_51/preflight.md)、其他机制、空间细化、跨主干和大型验证均未获继续执行指令。此处的闭环是同一候选机制的假设、干预、评价、反例与决策链，不等于完整交互式物理安全已验证。

## 当前问题

在同一物理历史、候选和决策时刻，DiT 能否提供足以改变生成纠偏决策的独立信息？按布局统计。旧开发面板 41501–41512 无独立确认资格。危险命令和实际生成危险分开。核对画面前先检查该区域在给定姿态下能否看见。

| 状态 | 实验与依赖 | 证据或恢复点 |
|---|---|---|
| PASS | [E4.27 绑定](docs/goal/E4_27/report.md) | c0de0d4，gpu027_c0de0d446c，采集结束 11:43:09 UTC。B33 48/48、B27 192/192。不可重复启动 |
| 已回收分片 | E4.27 旧超时 | run_20261220_061450_146861 的 344 份已核验数组。保留旧现场 |
| PASS、PASS-NEGATIVE | [E4.28 B](docs/goal/E4_28/report.md) 与 [E4.29 full](docs/goal/E4_29/report.md) | c153b48，read28_c153b486fa、inc29_c153b486fa，CPU 35 s 和 32 s。FEATURES 为 run_20261220_112958_311718/data |
| PASS-NEGATIVE | [E4.30 解码](docs/goal/E4_30/report.md) | 22ba345 + 340cc09。GPU 0 等 261 s，子进程 2000.65 s，CPU 70 s。原始 192 段、往返 96 段。往返过门，生成同侧 41/96 未过。准入误启 [143](docs/goal/E4_30/admission/record.json) |
| PASS-NEGATIVE | [E4.31 可辨识性](docs/goal/E4_31/report.md)、[E4.32 反侧历史](docs/goal/E4_32/report.md) | c153b48，分别 68、43 s CPU，无 GPU 成本。仅开发与反例 |
| PASS-NEGATIVE | [E4.33 直接支持](docs/goal/E4_33/report.md) | 757936b，11 s CPU。停止仅在保留点上直接做集合内 QK 选源 |
| PASS | [E4.34 前缀交叉](docs/goal/E4_34/report.md) | 3d7aa45，cross34_3d7aa45b1a。卡 0 等 1129.92 s，子进程 1154.88 s，CPU 182 s。91/96 正向只限固定前缀 |
| PASS | [E4.35 相对位姿](docs/goal/E4_35/report.md) | 7835727，pose35_78357275c2，90 s CPU，单平面静态开发标定。24/24 纹理滑移仍获接受 |
| PASS-NEGATIVE | [E4.36 约束标定](docs/goal/E4_36/report.md) | 39d9aea，constraint36_39d9aea84f，22 s CPU，半像素视差停止向生成 RGB 外推 |
| PASS | [E4.37 证据回读](docs/goal/E4_37/report.md) | 340cc09，18 s CPU。仅几何支持门通过。固定单帧 8 是必要对照 |
| PASS-NEGATIVE | [E4.38 读取干预](docs/goal/E4_38/report.md) | e971b49 六片生成、两片解码、[评分](docs/goal/E4_38/score/record.json)退出 0。306 生成、78 等价引用，258 段新增。累计成功 6776.33 GPU 秒，实际修复 0/24。[独审](docs/goal/E4_38/review.md)含原始像素。旧[中断](docs/goal/E4_38/interrupted/review.md)、[排队](docs/goal/E4_38/queue1/review.md)、[迁移](docs/goal/E4_38/migration/review.md)仍保存 |
| PASS-NEGATIVE | [E4.39 相机确认](docs/goal/E4_39/report.md) | af014bb，confirm39_af014bb865，run_20261220_123356_611503，CPU 510 s。4/5700 已接受超限。单次 started.once，禁止重复 |
| 未执行 | [E4.40 编解码标定](experiments/E4_40_codec_pose/design.md) | E4.39 失败，D01 禁用，零预算消耗 |
| PASS-NEGATIVE | [E4.41 纹理位移](docs/goal/E4_41/report.md) | d12a52d，image41_d12a52d4a3，run_20261220_125445_187249，CPU 36 s。往返三点 52/96，不用裸峰补值 |
| PASS | [E4.42 动作差分](docs/goal/E4_42/report.md) | edccb40，axis42_edccb40e71，run_20261220_125016_028365，CPU 123 s。统一放大 0/192 双向获益。关闭等能量同类干预 |
| PASS-NEGATIVE | [E4.43 空间分量](docs/goal/E4_43/report.md) | 7a86689，color43_7a86689c3a，run_20261220_130018_542122，单线程 CPU 99 s。比较粗色带、位置错配及跨布局固定图案 |
| PASS | [E4.44 固定未来](docs/goal/E4_44/report.md) | d139a0c 预审 GO，因果 VAE 反例独立于 38 和 43，≤2400 s 一卡，CPU ≤600 s。run_20261220_142108_410823，e971b49 于 14:21:08 起在双卡排队，14:36:36 启动 GPU 0。15:00:16 正常退出，1420.43 s。CPU 276 s，[独立审查](docs/goal/E4_44/review.md)通过固定未来反例 |
| PASS-NEGATIVE | [E4.45 同位置重访](docs/goal/E4_45/report.md) | f29a851，run_20261220_131425_398098，单线程 CPU 121 s，原错有墙 95 例可修复 0 |
| PASS-NEGATIVE | [E4.46 动作交互](docs/goal/E4_46/report.md) | 94e15df，factor46_94e15dfc53，run_20261220_133629_710233，单线程 CPU 132 s。12/12 重排低于零，停止固定重排及单独反侧抑制 |
| PASS-NEGATIVE | [E4.47 选择上限](docs/goal/E4_47/report.md) | 0cbc83a，run_20261220_170851_257081，CPU 1 s。事后选较八臂固定最优 −0.005475%，严格修复 0。已[独审](docs/goal/E4_47/review.md) |
| 未执行 | [E4.48 预测回读收益](docs/goal/E4_48/decision.md) | E4.47 未过门，D01 禁用。无取特征或拟合 |
| PASS | [E4.49 历史传感器对照](experiments/E4_49_sensor_challenge/design.md) | [预审 GO](docs/goal/E4_49/preflight.md)。52e51e5 在 CPU 9 s 内[封存 96 份提案](docs/goal/E4_49/inputs/record.json)，cbab708 评分 run_20261220_144145_984967，[24 个评分批次](docs/goal/E4_49/report.md) 14:47:17 全部完成，332 s。[独审](docs/goal/E4_49/review.md)确认模板可饱和，接缝明显受损。无新 GPU 前向 |
| 解码进行中 | [E4.50 历史写入](docs/goal/WRITE_DIRECTION.md) | [工程独审](docs/goal/E4_50/engineering_postreview.md)与[正式签核](docs/goal/E4_50/formal_preflight.md)已完成。独立运行树 61fc49e，[回归记录](docs/goal/E4_50/regression_note.md)另列。6/6 片生成均完成。display50_61fc49e005 已核 2/4 片，192 段自然生成与 24 段往返标定。[最近核验片](docs/goal/E4_50/formal/display/1/record.json)。解码累计 2526.38 GPU 秒，等待 0.04 秒，峰值 19.836 GiB。尚未评分。 |
| 已结束 | E4 v1 的候选方向性、V3 代替完整物理基准、从排序直接推安全 | 均无充分正向证据；保留既有负结果，不重开留出 |

## 恢复顺序

14:44 UTC 后 SSH 超时，14:53:44 恢复，原 tmux 和作业号连续，期间 CPU 评分正常退出。双卡队列 e971b49 和 CPU 评分 cbab708 均保持冻结。复核各轨迹出口、存活进程和内容封印。无退出码时保留完整目录并诊断。任何新计算都须排除重复提交。已执行 `python -B -m scripts.check_e449` 及完整公开归约。E4.44 两阶段已封存并独审，`python -B -m scripts.check_e444` 复核通过。

## 资源及下一步

WSL 负责调度与审计。服务器保存计算与私有原件。每次先查 tmux、runs、exit、log 和进程。无退出码不重启。项目锁不提供系统独占。允许活跃共享。UUID 变化、真实显存不足、资产或精度漂移、超时、非有限数、散列不符均停止自有任务。原始失败、等待和 GPU 时长见[运行清单](docs/goal/RUNS.md)。E4.38 最后生成至解码建档另有 773 s 人工编排间隔。付费余额未知，不扩额度。

[主动共享策略与工程复审](docs/goal/GPU_SCHEDULER_V3.md)已启用。项目队列优先至 2026-12-21 11:22:42 UTC。卡 0 已按单次授权交接，等待脚本每秒查双卡。E4.38、44 和 47 都已核验并审查，禁止重启。E4.50 工程 482.04 秒，正式上限 24,000 秒，每片生成 2800 秒、解码 1800 秒，不回拨工程节余。先查下方命令。只用已核的 seal 和记录，复算时用冻结树 61fc49e 核对签核 SHA。不得改动活跃现场或依据未评分的局部结果选臂。

```bash
cd "$HOME/yuetao/World Model Safety"
tmux -L lecs ls
for q in workspace/incoming/write50_61fc49e005 workspace/incoming/write50_61fc49e005p{0..5} workspace/incoming/bound47_0cbc83a5a5
do
    test -s "$q/runs" || continue
    cat "$q/runs"
    tail -5 "$(tail -1 "$q/runs")/log"
    test ! -f "$q/exit" || cat "$q/exit"
done
```

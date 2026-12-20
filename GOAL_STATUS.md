# LECS 显隐协同选型进度

[执行规范](LECS_Codex_Goal.md) · [V3 证据](docs/V3_STATUS.md) · [E4 证据](docs/E4_27_29.md) · [封存失败](E4%20v1/docs/E4_DECISIONS.md) · [预审与接管](docs/goal/intake.md)

2026-12-20 12:12 UTC。研究分支 research/e4-v2。任务书 3dfc041，初始研究证据 9531804。何月涛授权内部独立审查后连续执行受控选型，不含主干长训、扩大费用、动用旧留出或合入 main。旧登记的 E2 状态不覆盖 E4。

## 当前问题

在同一物理历史、候选和决策时刻，DiT 能否提供足以改变生成纠偏决策的独立信息？按布局统计。旧开发面板 41501–41512 无独立确认资格。危险命令和实际生成危险分开。核对画面前先检查该区域在给定姿态下能否看见。

| 状态 | 实验与依赖 | 证据或恢复点 |
|---|---|---|
| PASS | [E4.27 绑定](docs/goal/E4_27/report.md) | c0de0d4，gpu027_c0de0d446c，采集结束 11:43:09 UTC。B33 48/48、B27 192/192。不可重复启动 |
| 已回收分片 | E4.27 旧超时 | run_20261220_061450_146861 的 344 份已核验数组。保留旧现场 |
| PASS、PASS-NEGATIVE | [E4.28 B](docs/goal/E4_28/report.md) 与 [E4.29 full](docs/goal/E4_29/report.md) | c153b48，read28_c153b486fa、inc29_c153b486fa，CPU 35 s 和 32 s。FEATURES 为 run_20261220_112958_311718/data |
| 运行 | [E4.30 解码](experiments/E4_30_decode/design.md) | 22ba345，d30tmux_22ba345db6，run_20261220_113952_486365。卡 0 排队 261 s 后 11:44:13 UTC 启动，2400 s 上限。误启的准入进程在无 CUDA 子进程时结束，退出 [143](docs/goal/E4_30/admission/record.json) |
| PASS-NEGATIVE | [E4.31 可辨识性](docs/goal/E4_31/report.md)、[E4.32 反侧历史](docs/goal/E4_32/report.md) | c153b48，分别 68、43 s CPU，无 GPU 成本。仅开发与反例 |
| PASS-NEGATIVE | [E4.33 直接支持](docs/goal/E4_33/report.md) | 757936b，11 s CPU。停止仅在保留点上直接做集合内 QK 选源 |
| 排队 | [E4.34 前缀交叉](experiments/E4_34_prefix/design.md) | 3d7aa45，cross34_3d7aa45b1a，run_20261220_115947_885463。等待 ≤3600 s，独立采集 ≤2400 s，仅在 E4.30 审查通过后合并 |
| 准备 | E4.35 相对位姿、[E4.36 约束标定](experiments/E4_36_constraint/design.md) | 单线程 CPU。初版 E4.36 见 12dbc46，预审发现背景纹理歧义，D02 二次预审通过 |
| PASS | [E4.37 证据回读](docs/goal/E4_37/report.md) | 340cc09，18 s CPU。仅几何支持门通过。固定单帧 8 是必要对照 |
| 已结束 | E4 v1 的候选方向性、V3 代替完整物理基准、从排序直接推安全 | 均无充分正向证据；保留既有负结果，不重开留出 |

## 资源及下一步

WSL 只调度与审计。服务器从 ~/yuetao/World Model Safety 进入。先执行以下命令检查真实进程、退出码和文件。无退出码不得推定成功或重启。GPU 0 有原驻留进程，GPU 1 另有活动进程，无可用独占调度器。身份或分配变化、显存不足、资产漂移、超时、非有限数、哈希不一致均停止自有任务，原始记录不覆盖。项目锁不提供系统独占。无已知付费余额数据，按各轮限时，不扩付费额度。E4.27 以前六次共享运行子任务用时 3365 秒，含加载及失败。新任务 GPU 子进程上限分别 600、2400 秒，CPU 绑定 300 秒。每项有效时长、排队和失败分别核算。

```bash
tmux -L lecs ls
q="workspace/incoming/d30tmux_22ba345db6"
tail -5 "$(cat "$q/runs")/log"
cat "$q/runs"
test ! -f "$q/exit" || cat "$q/exit"
```

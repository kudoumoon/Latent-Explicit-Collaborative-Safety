# LECS 显隐协同选型进度

[执行规范](LECS_Codex_Goal.md) · [V3 证据](docs/V3_STATUS.md) · [E4 证据](docs/E4_27_29.md) · [封存失败](E4%20v1/docs/E4_DECISIONS.md) · [预审与接管](docs/goal/intake.md)

2026-12-20 12:36 UTC。研究分支 research/e4-v2。任务书 3dfc041，初始研究证据 9531804。何月涛授权内部独立审查后连续执行受控选型，不含主干长训、扩大费用、动用旧留出或合入 main。旧登记的 E2 状态不覆盖 E4。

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
| 运行 | [E4.34 前缀交叉](experiments/E4_34_prefix/design.md) | 3d7aa45，cross34_3d7aa45b1a，run_20261220_115947_885463。卡 0 等 1130 s，12:18:38 UTC 开始，上限 2400 s，E4.30 已满足合并前提 |
| PASS | [E4.35 相对位姿](docs/goal/E4_35/report.md) | 7835727，pose35_78357275c2，90 s CPU，单平面静态开发标定。24/24 纹理滑移仍获接受 |
| PASS-NEGATIVE | [E4.36 约束标定](docs/goal/E4_36/report.md) | 39d9aea，constraint36_39d9aea84f，22 s CPU，半像素视差停止向生成 RGB 外推 |
| PASS | [E4.37 证据回读](docs/goal/E4_37/report.md) | 340cc09，18 s CPU。仅几何支持门通过。固定单帧 8 是必要对照 |
| 排队 | [E4.38 读取干预](experiments/E4_38_reread/design.md) | 8b6d97e 封存[输入](docs/goal/E4_38/inputs/seal.json)，5 s CPU。eaeecf7 首分片 gen380_eaeecf70f1，run_20261220_123357_847281。等待不超过 3600 s，6 份生成和 2 份解码各 ≤2400 s，最多 5.33 卡时。成功后再派下一分片 |
| 运行 | [E4.39 相机确认](experiments/E4_39_confirmation/design.md) | af014bb，confirm39_af014bb865，run_20261220_123356_611503，单次 started.once，CPU ≤1800 s，禁止重复 |
| 准备 | [E4.40 编解码标定](experiments/E4_40_codec_pose/design.md) | 依赖 E4.39 独立审查，尚未开算 |
| 已结束 | E4 v1 的候选方向性、V3 代替完整物理基准、从排序直接推安全 | 均无充分正向证据；保留既有负结果，不重开留出 |

## 资源及下一步

WSL 只调度与审计。服务器从 ~/yuetao/World Model Safety 进入。先执行以下命令检查真实进程、退出码和文件。无退出码不得推定成功或重启。GPU 0 有原驻留进程，GPU 1 另有活动进程，无可用独占调度器。身份或分配变化、显存不足、资产漂移、超时、非有限数、哈希不一致均停止自有任务，原始记录不覆盖。项目锁不提供系统独占。无已知付费余额数据，按各轮限时，不扩付费额度。本次已结束 GPU 子进程含初始化 800+2000.65 s，另计 E4.27 卡 1 失败 260 s。E4.27 前历史共享运行 3365 s 另记。没有独占承诺，现有他人任务不改动。

```bash
tmux -L lecs ls
for q in workspace/incoming/{cross34_3d7aa45b1a,gen380_eaeecf70f1,confirm39_af014bb865}
do
tail -5 "$(cat "$q/runs")/log"
cat "$q/runs"
test ! -f "$q/exit" || cat "$q/exit"
done
```

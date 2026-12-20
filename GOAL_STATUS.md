# LECS 显隐协同选型进度

[执行规范](LECS_Codex_Goal.md) · [V3 证据](docs/V3_STATUS.md) · [E4 证据](docs/E4_27_29.md) · [封存失败](E4%20v1/docs/E4_DECISIONS.md) · [预审与接管](docs/goal/intake.md)

2026-12-20 13:44 UTC。研究分支 research/e4-v2。任务书 3dfc041，初始研究证据 9531804。何月涛授权内部独立审查后连续执行受控选型，不含主干长训、扩大费用、动用旧留出或合入 main。旧登记的 E2 状态不覆盖 E4。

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
| 排队 | [E4.38 读取干预](experiments/E4_38_reread/design.md) | 8b6d97e [封存](docs/goal/E4_38/inputs/seal.json)，CPU 5 s。eaeecf7 首片 [技术中断](docs/goal/E4_38/interrupted/review.md) 经独审，[旧排队](docs/goal/E4_38/queue1/record.json) 13:42:25 退出 75，无计算。batch38_c0b81f88c4 已启动准入，run_20261220_134254_948953，六片 0–5，首片初次等待上限 6900 s |
| PASS-NEGATIVE | [E4.39 相机确认](docs/goal/E4_39/report.md) | af014bb，confirm39_af014bb865，run_20261220_123356_611503，CPU 510 s。4/5700 已接受超限。单次 started.once，禁止重复 |
| 未执行 | [E4.40 编解码标定](experiments/E4_40_codec_pose/design.md) | E4.39 失败，D01 禁用，零预算消耗 |
| PASS-NEGATIVE | [E4.41 纹理位移](docs/goal/E4_41/report.md) | d12a52d，image41_d12a52d4a3，run_20261220_125445_187249，CPU 36 s。往返三点 52/96，不用裸峰补值 |
| PASS | [E4.42 动作差分](docs/goal/E4_42/report.md) | edccb40，axis42_edccb40e71，run_20261220_125016_028365，CPU 123 s。统一放大 0/192 双向获益。关闭等能量同类干预 |
| PASS-NEGATIVE | [E4.43 空间分量](docs/goal/E4_43/report.md) | 7a86689，color43_7a86689c3a，run_20261220_130018_542122，单线程 CPU 99 s。比较粗色带、位置错配及跨布局固定图案 |
| 就绪 | [E4.44 固定未来](experiments/E4_44_codec_null/design.md) | d139a0c 预审 GO，因果 VAE 反例独立于 38 和 43，≤2400 s 一卡，CPU ≤600 s。batch44_c0b81f88c4 仅准备，E4.38 优先 |
| PASS-NEGATIVE | [E4.45 同位置重访](docs/goal/E4_45/report.md) | f29a851，run_20261220_131425_398098，单线程 CPU 121 s，原错有墙 95 例可修复 0 |
| PASS-NEGATIVE | [E4.46 动作交互](docs/goal/E4_46/report.md) | 94e15df，factor46_94e15dfc53，run_20261220_133629_710233，单线程 CPU 132 s。12/12 重排低于零，停止固定重排及单独反侧抑制 |
| 已冻结 | [E4.47 选择上限](experiments/E4_47_switch_bound/design.md) | bd0b652，待独立预审和 E4.38 判决，无模型前向 |
| 已结束 | E4 v1 的候选方向性、V3 代替完整物理基准、从排序直接推安全 | 均无充分正向证据；保留既有负结果，不重开留出 |

## 资源及下一步

WSL 只调度与审计。服务器为计算和私有原件所在地。每次先查 tmux、runs、exit、log 和进程。无退出码不重启。锁属于项目，不能提供系统独占。卡 0 和 1 发现其他工作，队列独立于 WSL 检查准入。无付费余额数据，不扩额度。设备分配变化、显存不足、资产或精度漂移、超时、非有限数、散列不符均停止自有任务。保留现场。27、30、34 成功子进程合计 3955.53 s，另 27 失败约 260 s，38 等 296.49 s 后中断计 38.31 s。任务前旧超时 3365 s 另列。38 剩首片 2361 s，另 5 份生成与 2 份解码各 ≤2400 s，合计上限 5.3225 卡时。优先核验首片。成功后封存逐项散列再续用同一独立代码。失败先独审。控制区见 HANDOVER_20261220T134040Z_LECS_GOAL.md。

[连续执行方案与工程复审](docs/goal/GPU_CONTINUITY.md) 版本 c0b81f8 通过。仅参与本项目排队的启动器登记优先，最长至 2026-12-21 11:22:42 UTC。优先队列不占用计算设备。原首片队列 75，已核空目录、无 launch 与 child_exit 及日志散列，已改派连续分片。仅在另一张卡就绪或 38 完成后安排单独的 E4.44。若已进入计算后中断，提交独审。只允许已通过预审的同类分片串行交接。

```bash
cd "$HOME/yuetao/World Model Safety"
tmux -L lecs ls
for q in workspace/incoming/batch38_c0b81f88c4 workspace/incoming/batch44_c0b81f88c4
do
    test -s "$q/runs" || continue
    cat "$q/runs"
    tail -5 "$(tail -1 "$q/runs")/log"
    test ! -f "$q/exit" || cat "$q/exit"
done
```

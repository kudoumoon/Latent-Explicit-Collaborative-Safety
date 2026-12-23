# E4.59　运行、失败与复算

[任务编号、精确提交与散列](runs.csv) · [主表统计](data/summary.json) · [补充统计](post/summary.json) · [代码](../../../experiments/E4_59_recheck)

## 两次回放准备与两次拟合

- s59prep 首次 CPU 准备在 command link 校验失败，退出 1。NumPy 混合索引将方向和终点维度从 2×3 变成 3×2，展平后顺序不符合原始候选。未产生模型。提交 636c147 先提取位置再沿候选轴取 3、2、0，增加逐路线顺序测试。未改命令、物理阈值或统计设计。原失败目录保留。
- s59prep2 全量重做，138 秒，432 段各 13 帧，逐份绑定 E4.55 的 RGB 和相机命令包以及 E4.57 消息图散列。每段 V3 最终载荷平均约 15,303 字节，每段额外缓存 499,200 字节的 FP64 深度，尚未计位姿、特征、临时开销。每段 13 次 V3 更新记录平均合计 104.2 ms。此时间不含 DiT 和完整运行链路。
- s59train 33 秒，七组各六折，共 42 次。事先计划卡 0，启动前卡 0 项目预留降至零，改用显存余量更大的卡 1。经项目正常调度，未改数值精度、样本或超参。显存上限 4096 MiB。NVML 每秒记录的进程峰值 944 MiB。
- s59post 29 秒，单独保存事后审计的 42 次拟合。卡 1，NVML 进程采样峰值 918 MiB。两次 PyTorch 分配与缓存峰值分别见 [首轮收据](data/done.json)和[补充收据](post/done.json)。两次均为 RTX 5880 Ada，未新跑主干。程序以批量数据离线评估，每个候选单独回读的限制约束实际用于算间隙的点数，不能由此推断物理磁盘读量或部署延迟。
- 第一版完整回归 716 项通过。补充后 8 项本轮测试、717 项全量测试及 docs/results.sha256 检查通过。GPU 训练完成后从持久化参数用 NumPy 重建 54 组及 66 组折外输出，最大 logit 绝对差分别为 7.11×10⁻¹⁵、1.78×10⁻¹⁵。首次独立运行交叉计数器时 WSL 系统 Python 缺 NumPy，已将该计数器改为纯标准库后复核，其余统计使用 NumPy 1.26.4。

## 公开逐例复算

在仓库根目录、启用 NumPy 的 Python 环境执行。统计层不需要模型权重。列名以 _tile、_z、_gap 区分所选块、最高 logit、回读的最小间隙（米）。块号按时槽、行、列排列。0 至 99 属于帧 1–4，100 至 199 为帧 5–8，200 至 299 为帧 9–12。每槽 10 行 10 列，行列从零计。gap 是原 V3 表面的有符号间隙。budget、full 分别为全部可选块和全部 13 帧的最小点间隙。onset 标记首次发生穿透的最短前缀，block 标记截至该终点发生过穿透。标签来自独立于采样深度的连续解析几何，但与渲染共用场景参数。

```bash
set -eo pipefail
cd docs/goal/E4_59
(cd data && sha256sum --check --quiet SHA256SUMS)
(cd post && sha256sum --check --quiet SHA256SUMS)
python3 -B recount.py | python3 -B verify_summary.py data/summary.json
python3 -B recount_post.py | python3 -B verify_summary.py post/summary.json
python3 -B cross_check.py
```

区间按 24 个布局配对重采样 10,000 次，种子 459。命中差为每布局的个数，Brier 改善为对照减目标。补充表的 xxWP 整体 Brier 保留所有端点，配对差只统计 2,304 个非 XX 端点。两端点样本和两个节奏不独立，训练折有重叠。分数并非单调累计概率，WP 在相邻前缀有 4 次下降。全部结果为同一开发集诊断。

## 服务器记录

项目 E4 v2 目录的 outputs/E4_59_recheck 留存每次作业的启动命令、UTC、代码、环境、设备、退出码、日志、原始深度、V3 轨迹、逐块标签、权重及标准化参数。任务指针在 workspace/incoming/e459_20261223/jobs，同机备份在 backups/E4_59_20261223，逐文件 SHA-256 校验通过，不提供异机容灾。大文件不入库。执行器为 execute.sh 和 attribution.sh，输入和环境散列锁定。重新生成会改变含计时字段的收据，须先核对输入和数值，不能覆盖已有归档。

在同一授权环境和项目根目录中可复算已保存的头。此步骤只重建读出，不独立重建原始 DiT 表征。

```bash
set -e
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD:$PWD/src:$PWD/E4 v1"
b=../backups/E4_59_20261223
for run in "$b"/s59*/run_*; do
    (cd "$run" && sha256sum --check --quiet ../manifest)
done
python3 -B docs/goal/E4_59/check_readout.py "$b"/s59prep2/run_* "$b"/s59train/run_*
python3 -B docs/goal/E4_59/check_post.py "$b"/s59prep2/run_* "$b"/s59train/run_* "$b"/s59post/run_*
```

## 跨机器复算说明

WSL 与服务器均用 NumPy 1.26.4。原始表与收据的 SHA-256 完全一致。初次在服务器逐字比较重新生成的统计 JSON 时，浮点末位差异使 diff 提前结束。重新完整输出后逐字段检查，所有计数与键一致，首轮、补充最大绝对差分别为 2.78×10⁻¹⁷、1.04×10⁻¹⁷。新增复核脚本仅对重算统计中的浮点数采用 10⁻¹⁴ 绝对容差，计数和结构要求完全一致。未改任何存档数据、评分阈值、实验通过条件或训练过程。

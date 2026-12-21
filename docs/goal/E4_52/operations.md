# E4.52 D01　复核说明

[方案](preflight.md) · [主干运行版本 8e707f6](https://github.com/kudoumoon/Latent-Explicit-Collaborative-Safety/tree/8e707f678cce5f291012d605f9eb751f236e22b6/experiments/E4_52_history_binding) · [CPU 计分](../../../experiments/E4_52_history_binding/score.py)

## 版本与输入

本次复用经过授权的 HY60_v2 原始行和归档输入，代码不包含视频、模型、私有路径、候选级物理标签或可反推出图像的张量。受限材料需要独立的读取权限。实验编号 E4.52 与辅助手样本编号 E4-01、E4-07 属于两个体系。

|材料|要求|
|---|---|
|HY-WorldPlay AR distilled|[62 项冻结清单](../../../E4%20v1/outputs/E4_15_revisit/run_20261217_114216_342296/assets.sha256)，BF16。通过同一设备按块载入原始权重，保留完整原生注意力和选中历史|
|NoPeWorld|冻结的 Prediction B33 与 Collision B27，控制、温度和 KEEP 参数见 [protocol.py](../../../experiments/E4_52_history_binding/protocol.py)|
|输入|paired_dit_inputs.tar.gz、paired_dit_encodings.tar.gz、hy_support_contexts.tar.gz 中的指定文本缓存及 A/B 的 task1/rows/hy_worldplay.jsonl.gz|
|独立对照|paired_dit.tar.gz 仅供封存后的参考比较，hy60_labels.csv 仅供离线评分|
|时钟|F92 决策，z19 对应 F73–76。z20–23 对应 F77–92，仍可能包含历史影响。插入较早或较近编码不等价于替换原始物体|
|运行环境|原有 Python 3.10、PyTorch 2.8.0+cu128、NumPy 1.26.4、FlashAttention 2.8.3.post1。GPU 主进程与复核进程按物理 UUID 隔离|

## 可复核步骤

1. 在独立干净目录固定主干运行版本，核验原始资产、两个头以及代码。使用现有依赖和单独 HOME，关闭外部模型下载。将原始行的父目录指定为 PAIR_SAMPLE，归档目录指定为 PAIR_ARCHIVES，模型根指定为 A。将 PACK 指向新目录。清空 CUDA_VISIBLE_DEVICES 后运行 `python -B -m experiments.E4_52_history_binding.prepare`。保存准备脚本、退出状态以及输出文件摘要。每次准备单独留档，禁止覆盖旧包。
2. CPU 检查会移除未选中位置和决策后缀，保留首帧条件。四个未来位置在适配器完整形状中恒为零。保留原始相机矩阵经过官方 float32 读入后的精度。模型看不到标签文件。数据完整性受 [输入指纹](../../../experiments/E4_52_history_binding/protocol.py) 限制。加载动作与候选时测试值已与旧场景对照，无需重渲染生成新输入。
3. 本次 [execute.sh](../../../experiments/E4_52_history_binding/execute.sh) 是 LECS 研究分支上的受控入口。依赖私有存档中既有的项目资产台账、冻结的运行环境、pack 及其核验记录、一次性 TRACK、提交 REV、设备 UUID 表和准入设置。用于审计已运行版本。其他机器需重新核实迁移台账，不能删除门槛或以新权重替代旧权重。卡 0 驱动 12 次回放，卡 1 只在独立显存检查通过且已保存一间房的四种组合后加载头。头端重排固定 #0 和 #1，反转其余 32 项，输出先恢复原编号再应用选择器。
4. 计分不需要 GPU。授权访问私有运行目录的复核人可以使用以下命令。输出目录必须尚不存在。逐候选全表存放在私有目录，论文级汇总仅提供不含输入图像和张量的表格。

```bash
CUDA_VISIBLE_DEVICES="" python -B -m experiments.E4_52_history_binding.score \
  "$RUN" "$NEW_RESULT_DIR" "$HY60_LABELS_CSV" "$PAIRED_DIT_TAR_GZ"
```

## 汇总表字段

- panels.csv 记录各组通过数量、初排 top、回选 back、最终 pick。混合条件不填物理评价。危险放行数为过门的危险候选数，最终选错另计。
- effects.csv 的 d0、d2、d3 是对应动作的风险差，单位为概率。d03 和 d23 分别为 d0−d3、d2−d3。raw_safety_d03 等是原始安全 logit 的同一比较，正方向与风险相反。target、stable、specificity 是新增危险、始终安全移动组的平均风险变化和组间差。停车不进入这两个组。hidden_relative_L2 用对应模式的 AA 特征范数做分母。
- reference.csv 只用旧 bridge 中的 A 与 B，两者依次对应本轮 AA 与 BA。不同机器产生完全相同的哈希并非假定。order.csv 按房间、条件、模式和排列列出与本轮主卡的最大绝对差及判定一致性。未测项不计为通过。

## 实际运行与封存

2026-12-21 12:46:59 至 12:55:39 UTC。运行号 `run_20261221_124659_026097`。主进程、两次副卡复核与 CPU 计分均正常退出。时间按进程计，包含准备及等待时间，不能当成 CUDA 内核耗时。

| 工作 | 进程耗时 | PyTorch 分配峰值 | PyTorch 保留峰值 |
|---|---:|---:|---:|
| 卡 0 主回放 | 519.417 s | 7.72 GiB | 11.98 GiB |
| 卡 1 两次复核 | 4.372 s 和 4.175 s | 2.29 GiB | 2.36 GiB |

合计 527.96 进程秒。主回放上限 1,600 秒，复核每次上限 90 秒。卡 0 的进程 NVML 采样峰值 12.42 GiB。卡 1 仅在每间房的四个条件齐备后短时工作，与主回放并行。主卡退出约 1.34 秒后恢复预留，副卡两次各自恢复。单个训练进程同时使用双卡的场景只做了锁测试，未做整网训练。

冻结提交的隔离 CPU 回归第一次因缺少 PyBullet 导入而产生 30 个错误。将已有环境中的 PyBullet 与配套数据仅链接到临时测试目录，启用 E4.27 CPU 选项并恢复历史输入变量，最终 646 项单测全部通过。未修改长期环境。保留早期依赖缺失、缺少变量、跳过和最终通过的日志。原始运行记录、输入、计分全表、校验和与失败记录另在服务器备份，校验通过。

[运行摘要](data/summary.json) 给出执行版本、计分代码摘要及五张表的 SHA-256。公开四张汇总表，保留原始换行。逐候选表 candidates.csv 与逐项真值留在受限存档。CPU 计分程序于主干运行后单独归档，按摘要复核，未纳入冻结提交。使用 Python 标准库可在仓库根目录生成与报告相同的图，输出文件应为全新路径。

```bash
python -B -m unittest discover -s tests -p 'test_e452_archive.py' -v
python -B docs/goal/E4_52/plot.py /tmp/e452-contrast.svg
cmp docs/goal/E4_52/risk.svg /tmp/e452-contrast.svg
```

以上四项归档测试只需公开表格，核验摘要、表格完整性、全部 24 组风险对比与图表。复算风险对比使用绝对动作安全分 p0、p2、p3，不依赖已计算的双差列。它们在冻结版本的 646 项之外。

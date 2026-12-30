# E4.68-J　复现、审查与交接

2026-12-30 UTC。仅用 F3_13_joint_v2 train。研究分支 research/e4-v2，从 e92e475f 开始。[任务清单](results/runs.json)记录 18 个独立目录、快照提交、UTC、退出码和逐文件摘要。17 个正常结束，1 个数值失败。日志、原始训练曲线、预测、权重和逐例标签留在研究主机。备份与运行目录同机，未验证异地容灾。公开汇总可复算，完整训练需要获授权的原始资产。

## 结果边界

- 13 个母场景，每个三史，按母场景索引模 4 固定外折。39 条原指令，39 条停止，1,248 条扩展候选。各行具有相关性，不能当成 1,326 个独立实验。沿用开发集多轮选型，尚无独立泛化结论。
- HY 隐藏状态来自已校验的原始 B9、B21、H，取 0、24、36、44、48 时刻，每时刻 30 × 52 个位置，每层 2,048 维。读取原有 bfloat16 缓存后分层归一化，在 float32 学习。冻结生成主干和每个外折的跨时对应器。没有训练生成主干、重跑主实验或采集新数据。
- 单张 RTX 5880 Ada，服务器设备 1。Python 3.10.12、PyTorch 2.8.0、NumPy 1.26.4。禁 TF32，确定性算子，CUBLAS_WORKSPACE_CONFIG=:4096:8。三种子 6801、6802、6803。J1、J3、J5 分别 72、72、84 次折内拟合，AdamW，学习率 .003，衰减 .01，裁剪 5，10 轮，每轮三批完整母组。J4 独立 144 次凸拟合，沿用 H5 求解器。任务启动时保留硬件与依赖快照。
- 命中指五个历史时刻有代理的 78 条活动危险中，前四地址至少一个匹配。联合命中还要求发出预警。地址分数逐种子平均后排名。风险概率逐种子合成后平均，阈值固定 .5。I 支持条件只保护进入修正前的正向预警，不改变连续分数。Brier 用保护前连续分数。时序对应、位置命中、依据依赖、预警和执行是不同结果。
- 复核用已有 H5 几何购票和同折系数。每史 4 块、3 帧、每块去掉中心后 143 个深度值，总计 66,924。比较同一物理输入成本，未等化推理时间。J3/J5 将原来拟合整体危险的增量转给第二分量，不解释为校准概率。J1/J2 训练分母存为各批次的轮内均值，J5 掩码批次另存检查点。J4 无内层交叉拟合。所有失效与重跑都保留，见[失败记录](FAILURES.md)。

## 如何复核

在仓库根目录执行。第一组只使用 Python 标准库及公开汇总。

```bash
sha256sum -c --quiet docs/goal/E4_68J/public.sha256
python -I -S -B docs/goal/E4_68J/verify.py
```

研究环境回归测试。研究主机快照另含 E4 v1 与旧环境的只读依赖，完整环境见各任务 launch.sh 和 packages。最后的 j68test3 通过 30 项专项、2,349 项全量单测和原有 docs/results.sha256。测试计数是两次独立发现，不能相加。

```bash
PYTHONPATH=.:src python -B -m unittest discover -s tests -p 'test_e468j*.py' -v
PYTHONPATH=.:src python -B -m unittest discover -s tests -v
python -I -B docs/goal/E4_68J/private.py "$BACKUP"
```

复现实验时按任务清单的提交使用独立快照、单卡授权环境和新建的空目录。指令中的 PREP、CAP、TARGET 分别指 f68prep1、f68cap2 的运行目录及 f68targ1 的 targets.npz。MAP、G4、REP 指 g68align1、g68map1、g68labels1，H5 指 h68update1。ROOT 指私有 F3 包，OUT 为每次新建的输出目录。后续参数以任务号代指运行目录。通过 python -B -m experiments.E4_68J_evidence.模块名 调用。

| 任务 | 模块和位置参数 |
|---|---|
| j68fit1 | train OUT PREP TARGET CAP MAP REP |
| j68eval1 | evaluate OUT PREP TARGET G4 H5 j68fit1 |
| j68edit1 | exchange OUT PREP CAP MAP G4 j68fit1 |
| j68read1、j68read2 | attribution OUT PREP TARGET j68edit1。首版按提交 eb1bf95f，双向版按 f824092f |
| j68own1 | owners OUT ROOT TARGET |
| j68source1、j68source2 | compete OUT PREP TARGET CAP MAP REP j68own1。首版失败，只用第二次的封存结果 |
| j68eval3 | evaluate OUT PREP TARGET G4 H5 j68source2 |
| j68proof1 | proof OUT PREP TARGET G4 H5 j68own1 j68source2 j68eval3 |
| j68late1 | residual OUT PREP TARGET CAP MAP G4 H5 |
| j68judge1 | judge OUT PREP TARGET G4 H5 j68own1 j68late1 |
| j68source3 | compete OUT PREP TARGET CAP MAP REP j68own1 chain product maskmax chain_geo chain_mean chain_sever chain_roll |
| j68eval4 | evaluate OUT PREP TARGET G4 H5 j68source3 |
| j68chain1 | chain_score OUT PREP TARGET G4 H5 j68own1 j68source2 j68source3 j68eval4 |

## 独立审稿结论

- **J1/J2**　j_peer 独立复核四份摘要链、84 组评估与 35 组干预汇总。不同种子并不稳定。移除整个事件不构成地址因果证据。建议补齐两个供体方向的质量，已用原始编辑复算，保留两个版本。复现指风险和地址数组相同，预测包还包含不同字段。
- **J3/J4**　j3_review 核查组件标签与预警转移，建议保留物理来源分解，淘汰当前替换方案。冻结断开配对和断开后重训回答不同问题。J4 的局部差异改善整体 Brier，三个种子的原指令 Brier 均恶化。替换为错误历史只是反事实检验，不能充当可部署策略。
- **J5**　j_final 独立核对 J3 复算、J5 四份回执和 84 个权重条目。冻结合成足以恢复换史次序。去耦重训在主比较同时减少漏警和误警。条件辅助监督的独有价值未证实。J3 在两套评分脚本的集成连续指标有约 1e−8 量级舍入差异，报警计数相同。不能用近零差值的符号证明语义依赖。
- 审稿人仅接触代码和汇总。主执行者另在服务器用 private.py 核验私有文件摘要、逐例预警、两个种子的遮蔽和正文案例。这不是第二个团队的独立训练复现。保留 I8，暂不进入主实验。

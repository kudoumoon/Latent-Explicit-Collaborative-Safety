# E4.68-L　复现、失败与独立审查

[结论](README.md) · [数据接入](ACCESS.md) · [原始运行摘要](results/runs.json) · [代码](../../../experiments/E4_68L_evidence/)

## 范围与版本

研究分支 research/e4-v2，起点 5edfd1f，冻结 K 的历史版本。运行清单保留每次提交、UTC、完整原始文件摘要、退出码、设备与测试数。9 个成功研究或接入任务、两次全仓回归、一次失败导出。标签、私有逐例、阵列、视觉资产和训练权重均留在服务器。P0 后接入的双来源标签与同版 F3 已有归档一致。P1、P2 只作受限接入审计。冻结 V3、C17 和已有空间保护，未重跑独测，未修改正式执行策略。

Linux 和 Python 3.10，NumPy 1.26.4、SciPy 1.15.3、Torch 2.8.0。三个计算任务按项目租约使用 GPU 1。其余任务用 CPU。P2 子进程使用交付方自己的 cpu.sh 环境。F3 复用原多层特征缓存，按原精度训练。分折为零基母序号模四，同母三段历史同行。种子 6801、6802、6803。内层每一对留出的折共享对应器，六组各训练三个 G4，10 轮。新方向门使用固定单位 L2 和 0.5 阈值。

首版协议“只有映射及候选级已有监督可用”措辞偏窄。新门只学习训练折候选危险标签，继承 G4 使用训练折物证、逐块未来、对应与物理回复，K2 使用训练折分源标签。L3 另用训练折的固定与活动标签。未发现外折真值输入推理。双来源配对仅用于评分，条件模型使用训练折内全体符合条件的同母同指令对，推理不读取兄弟历史。开发集已多次用于设计，不能作为最终泛化估计。

## 复核入口

```bash
A=docs/goal/E4_68L
sha256sum --check --quiet "$A/public.sha256"
python3 -I -B "$A/verify.py"
python -I -B "$A/private.py" "$BACKUP"
PYTHONPATH=.:src python -B -m unittest discover -s tests -p 'test_e468l*.py' -v
```

公开校验仅需标准库。私有校验需要原封存目录与 NumPy，布局为 `$BACKUP/<任务号>/files/`。全仓回归还要加载项目环境和早期实验绑定，精确命令、输入与依赖保留在对应目录的 launch.sh、config、inputs.sha256 与 packages。两次回归通过 2,408 与 2,410 项测试，最终其中 L 专项 41 项，归档校验通过。未将两次回归相加。

**可独立复现的连续双障碍样本** 只依赖标准库。在仓库根目录运行，使用新的空目录。recheck 固定本版首查回执摘要，如跨平台数值或实现版本变化应先审查差异。

```bash
P=experiments.E4_68L_evidence
D=$(mktemp -d)
python3 -B -m "$P.controlled" "$D/first"
python3 -B -m "$P.recheck" "$D/second" "$D/first"
```

### 受限数据复现顺序

仅在获授权的研究环境按资源租约执行。每个 NEW_* 指向不同的空输出目录。旧变量沿用 [K 级审计](../E4_68K/AUDIT.md) 中的任务。ROOT 指向 F3_13_joint_v2，LINK 为 g68pairs1/truth.npz，REPLIES 为 g68labels1/replies.npz。P0、P1、P2 与 ROUTE_P0 分别为本批三个目录和受信分发目录。L 的输入在训练与预警评分前分开封存。跨运行引用固定原回执，精确回放时 NEST、GATE、DUAL、BATCH 使用核验过的原版，禁止绕过摘要检查拼入新预测。

```bash
export PYTHONPATH=".:src:E4 v1:$PYTHONPATH"
export PYTHONHASHSEED=0 CUBLAS_WORKSPACE_CONFIG=:4096:8 OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
P=experiments.E4_68L_evidence
python -B -m "$P.nested" "$NEW_NEST" "$PREP" "$CAP" "$TARGET" "$LINK" "$REPLIES" "$FIELD"
python -B -m "$P.trace" "$NEW_TRACE" "$ROOT" "$PREP" "$CAP" "$TARGET" "$G4" "$H5" "$FIELD" "$FIT" "$DISPUTE"
python -B -m "$P.gate" "$NEW_GATE" "$PREP" "$TARGET" "$OWN" "$H5" "$FIELD" "$FIT" "$DISPUTE" "$NEST"
python -B -m "$P.evalgate" "$NEW_EVAL" "$PREP" "$TARGET" "$AUDIT" "$DISPUTE" "$GATE"
python -B -m "$P.dual" "$NEW_DUAL" "$PREP" "$P0/scoring/YueTao_targets.npz" "$P0/scoring/J" "$AUDIT" "$DISPUTE" "$FIELD"
python -B -m "$P.batch" "$NEW_BATCH" "$P0" "$P1" "$P2" "$PREP" "$ROUTE_P0" "$DUAL"
python -B -m "$P.transfer" "$NEW_TRANSFER" "$GATE" "$DISPUTE" "$DUAL" "$BATCH"
```

## 失败与审查结论

- 首次双来源导出 l68dual1 在写入半段索引时遇到 NumPy 整数序列化错误。保留 211 条已写记录和原始错误，改用原生整数，加入回归测试后另起 l68dual2。没有从半成品续接。
- 合成原型的第一版几何单测发现斜率 −0.14 会错过 B，四项中三项失败。按圆盘到线段距离修订为 −0.125，继而固定几何与 1 毫米容差。设计用于构造反例，不能当作自然分布样本。
- L1 独立审查核对冻结回放和局部干预。K2 回放最大绝对误差 5.14×10⁻⁸ 以内。零支持下仍会出现浮点微差，保留原符号计数，结论使用阈值改变、均值和控制区对比。未交换其他层或原始 HY 特征。
- L2 独立审查复算 46 种策略各三种子与集成共 184 行。检查六个折对、24 个方向和 240 次门拟合，目标值最大差约 7.1×10⁻¹⁵。首次辅助校验的 CPU 环境缺 SciPy，改用等价 NumPy 复算，无环境变更。去掉母组 7 后相对 I8 的漏警差由多 8 变为少 2。去掉母组 10 或 5，分别消除相对错址的漏警或误警优势。成对同址撤警的母组宏 AUC 为 0.634，双分数为 0.877。仅 4 个混合母组。
- 数据审查独立从原表按间隙重建 42 个双源锚点。活动先触 29，固定先触 13。34 组合只有 11 个历史对。支撑、等长、真实撤旧筛选均未发现可直接证明同一物体撤销的强样本。
- L3 独立重算 84 项拟合，损失最大差 1.42×10⁻¹⁴，预测最大差 2.22×10⁻¹⁶，逐例警态相同。成对同址与错址四格全对分别为 11/11、9/7、5/10。集成 10/6 的优势没有跨种子稳定性。固定来源的估计下界可能严重低于阈值。
- 几何审查核验首查及同一世界、同一时刻的二查。按有序观测包与动作计 40 至 80 种输入，按合并后的实际输入计 40 至 60 种，两者最低错误数相同。二查是额外付费的清晰观测。两种口径均不能证明模型学会撤警或可以安全放行。

**审查决议**　数据接口、可复核反事实、按来源更新的受控反例保留。双向改警门和 L3 条件学习未达到预定选型要求。保留现有 K 参照，待独立连续反馈后再评价撤警。

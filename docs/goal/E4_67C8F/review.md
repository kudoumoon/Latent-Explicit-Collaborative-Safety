# E4.67-C8-F　独立审查与运行恢复

[报告](report.md) · [预审协议](preflight.md) · [运行登记与指纹](runs.csv) · [汇总](summary.json) · [分组复算](audit.json)

**结论有条件通过。** 允许报告同一批开发历史中，固定物理复核预算下的物证检索差异，以及冻结读出的档间差敏感性。没有检验新环境、物证当前有效性、真实在线耗时、反馈训练收益或协同决策改善。V3、HY、C4 均保持冻结。

## 预审与独立复算

运行前 pref_author、pref_gap、pref_safety 分别检查方案、干预定义与安全边界。pref_gap 参与了干预实现。结果产生后另由三位未参与实现的审查者分工复算。下列浮点误差均为绝对误差，原约定上限为 1e−10。

|复算人|核验范围|结果与限制|
|---|---|---|
|post_f8_sources|F1 从原相机、C2 与 C4 读出重建 20 种方法 × 759 个动作|15,180 次提名、顺序、池内有证与最终命中一致。来源分数最大误差 1.78e−15，重叠误差 0，分组配对和删组误差不超过 2.78e−17。联合头对几何头 7 组胜、2 组平。去掉 G 的组差对删组敏感。|
|post_fg8|F2 原版及三种干预，4 对同命令与 3 个四格|3,036 个首选地址全部一致，logit 最大误差 2.31e−14，三种干预的地址误差不超过 1.98e−14，配对撤回量误差不超过 1.78e−14。保留共同旧差与两端均去差两项恒等式误差分别不超过 1.33e−14、1.60e−14。|
|post_f8_cost|F3–F5 重建 78 个方法与预算组合|59,202 个逐动作结果、分组、预算、反馈与报警交叉表一致。组均最大误差 1.11e−16。核对两份封存清单和 23 段开发输入，恢复前后提名与逐动作结果完全相同。|

第二对原命令没有可匹配对照（0/221）。Q1 中绕行动作在另一路的 7 个直接有证位置上均不查询第二档。Q2、Q3 共享历史，精确匹配仅 3/87、11/89。不能用这组样例推断物体级因果作用或主干形成表征的机制。

## 为什么首次失败

- `s67c8fscore1` 在 a72d987 上运行，已封存提名、物理复核选择和逐例评分，汇总时因错误数学断言退出 1。原目录保留 41 项校验。第一轮专项 10 项与完整 978 项均通过，未覆盖该错误。
- check_f2_identity 独立检查发现，逐地址相同的加数在跨地址非线性汇总中仍会改变相对权重。第 1 对原命令保留共同旧差后，两段历史的 logit 差为 0.5244148746503567。两端同时去差则为 0.24198902899209074。此前错误要求二者相等。

令 A⁻ 与 A⁺ 为两段历史都把第二档设为第一档后的地址分数，pⱼ = q₂,ⱼ g⁻ⱼ 为旧差对第 j 处的贡献，L 是可查询位置上的 logsumexp。在相同相机、轨迹与偏置下，原增幅减去全域恢复撤回量应为

```text
L(A⁺ + p) − L(A⁻ + p)
```

同时去差则是 L(A⁺) − L(A⁻)。取 A⁻ = (0, 0)，A⁺ = (log 2, 0)，p = (log 2, 0)，两者分别为 log(5/3) 与 log(3/2)。此次修正保留两项，分别核验，并增加非均匀权重反例测试。

- `s67c8fscore2` 在 49a8fef 上用[指定父任务恢复程序](../../../experiments/E4_67C8F_sources/recover.py)新建目录。先校验失败清单、每个文件与协议，再从原件恢复 23 段提名和原物理选择，只重新评分、汇总和执行配对诊断。逐动作 outcomes、risk 与原件逐字节相同。退出 0，43 项校验。第二轮专项 11 项及完整 979 项通过。没有修改样本、报警阈值、匹配规则、模型、精度或容差。

## 决策数据可用性

同批 C2 归档含相机内参、位姿、动作、投影与历史深度统计、逐候选物证计数和标签。没有同一候选对应的 V3 最终决策与当前物证适用性记录。已查的其他合成决策记录以及 E4.66-B 材料与本批不对齐。旧回放使用 80×60、OpenGL 相机，V11 使用 832×480、CV 相机，时间采样和历史长度也有差异。未跨数据源拼接。F5 只核对报警与历史物证，实际安全收益不可估计。

## 如何核验

研究分支可直接从公开汇总重建表格和图形。

```bash
python3 -B docs/goal/E4_67C8F/recount.py
python3 -B docs/goal/E4_67C8F/plot.py | cmp - docs/goal/E4_67C8F/response.svg
```

在服务器 E4 v2 工作树核对原始证据。首次作业的输入须按其自身提交核验。

```bash
base=outputs/E4_67C8F_sources
first="$base/run_20261225_175602_340328"
last="$base/run_20261225_175747_187505"
for d in "$first" "$last"
do
    (cd "$d" && sha256sum --check --quiet manifest.sha256)
done
sha256sum --check --quiet "$last/inputs.sha256"
for f in "$first"/[0-9]*.json "$first"/{predictions,review,reviews.sha,outcomes,risk}.json
do
    cmp "$f" "$last/$(basename "$f")"
done
cmp "$last/summary.json" docs/goal/E4_67C8F/summary.json
python3 -B docs/goal/E4_67C8F/audit.py "$last" | cmp - docs/goal/E4_67C8F/audit.json
```

如独立复跑，在 49a8fef 的干净副本核对 [C2](../E4_67C2/runs.csv)、[C4](../E4_67C4/runs.csv)、[C8-A](../E4_67C8A/runs.csv)、[C8-D](../E4_67C8D/runs.csv) 与 [C8-E](../E4_67C8E/runs.csv) 的输入和登记，使用原环境与全新空目录。完整流程入口如下，恢复程序仅接受本次指定失败清单。

```bash
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0
python -B experiments/E4_67C8F_sources/run.py "$NEW_DIR"
```

# E4.53　复算、执行与证据索引

[报告](report.md) · [预审](preflight.md) · [锁定判据](reader_plan.md) · [审查](review.md) · [17 条运行索引](runs.csv) · [数据校验清单](data/SHA256SUMS) · [源码](../../../experiments/E4_53_segment/)

## 公开表复核

以下命令只需要 Python 3.10 或更高版本的标准库和常用系统工具。绘图和交互页写到新目录，保留已归档的文件。

~~~bash
cd docs/goal/E4_53
(cd data && sha256sum --check --quiet SHA256SUMS)
python3 -B recount.py
dest=$(mktemp -d)
python3 -B plot.py "$dest/off_axis.svg"
python3 -B explorer.py "$dest/explorer.html"
cmp off_axis.svg "$dest/off_axis.svg"
cmp explorer.html "$dest/explorer.html"
~~~

- [测试折](data/test/)和[验证折](data/val/)各九张表。每个阶段、每个布局只进入一次。两者共享布局和部分训练样本，不能合并为两份独立证据。
- scores.csv 保留合成路径逐段原始预测。first 的 0、1、2、3 表示初段、近段、远段、全程未穿透。block 为走到该段终点的累计穿透。prediction 是官方安全概率 p，scene 是几何基线的累计穿透指示量，其余模型列是分段 h。other01 至 other22 的两位数字为 U、V、X 两轴上的循环偏移，跳过 00。samples 为投影采样数，不是独立样本数。
- effects.csv 逐条给出三选一分数和胜出间隔，layouts.csv 逐布局归并，intervals.csv 含各输入及配对差的重采样区间。rates.csv 的 false_safe 是漏放，false_block 是误拒。events.csv 为首穿四分类。centers.csv 为额外使用位置监督的场景回归。
- UE 公开两个汇总表，地图代号按原始地图名排序。test_fold 是划分名，evaluated_scene 是被评分的地图，验证折两者不同。ue_by_map.csv 同时保留身体与余量标签。ue_pair_summary.csv 的 positive 统计危险对的原始均分高于安全对的组数，all4_correct 统计该组四个长动作在门槛下均判断正确的组数。原始查询键、图像和单例数据保留在授权服务器。
- 图中的阈值翻转计数是对封存预测的事后分解。读出、训练集、测试集和门槛没有因结果改变。

## 版本与环境

| 冻结点 | 提交 | 范围 |
|---|---|---|
| 开发采集 |[b4c6a6b](https://github.com/kudoumoon/Latent-Explicit-Collaborative-Safety/tree/b4c6a6b47c4b73a606757414b5921883cb0e3ac8)|几何、封包、主干提交和入口|
| 正式采集 |[0548e8b](https://github.com/kudoumoon/Latent-Explicit-Collaborative-Safety/tree/0548e8bc30672b477aa9836a57958bbbf7314a55)|只新增副卡重放|
| 读出 |[53a8759](https://github.com/kudoumoon/Latent-Explicit-Collaborative-Safety/tree/53a875937ec6b41b41aecc37d27a830a00e76567)|投影、核、分折和训练|
| 正式评分 |[c55b76c](https://github.com/kudoumoon/Latent-Explicit-Collaborative-Safety/tree/c55b76c22c93c1c458e8b6cea28433b678e94fe3)|读出未变，固定评价与预审建议的辅助分解|

设备为两张 RTX 5880 Ada，驱动 570.124.06。Python 3.10.12，torch 2.8.0，NumPy 1.26.4，SciPy 1.15.3，transformers 4.56.0，safetensors 0.8.0。完整依赖签名见 runs.csv。固定 CPU 双精度读出，HY 采用 BF16，VAE 沿用原生 FP16 自动混合精度。禁用 TF32。加载冻结 54 块 HY AR distilled 检查点，只执行取得 B33 需要的块 0–33。VAE 只编码。未做后续生成。文本条件固定，几何与相机只含已观察历史，风险诊断只读。沿用 [E4.52 依赖与原头配置](../../../experiments/E4_52_history_binding/protocol.py)、[冻结资产清单](../../../E4%20v1/outputs/E4_15_revisit/run_20261217_114216_342296/assets.sha256)。UE v0.1 使用 [pack.py](../../../experiments/E4_53_segment/pack.py) 锁定的清单。仓库不附需授权的权重或数据。

- 主干种子、检索点种子和配对重采样种子均为 453。独立开发布局 453001、453002，主集 453101–453124。13 帧、24 Hz，原生时间位置 [0, 1, 2, 3]。起末画面在每个合成历史内相同，同布局的九段历史互异。开发布局从全部拟合和推断统计中排除。
- 每条历史封存一次 4×30×52×2048 的 B33 和 32×4×30×52 的 VAE。每个采集包按键排序第一份额外重算，两张量逐值相等。34 个候选只共享一份 B33。重排固定 #0 和 #1，倒序排列其余项后恢复。主卡开发全部、主集及 UE 各第一份做重排。副卡逐份重放全部命令。容差 2×10⁻⁶，选择判定必须完全相同。
- 体表采样、窗口和风险集见 [reader_plan.md](reader_plan.md)。视觉向量宽度分别为 B33 24,576、全局 B33 65,536、VAE 384、两种 RGB 各 36、末帧 24。动作特征 4。相同的核与折划分没有消除特征维数、主干计算和历史压缩方式的差异。
- 合成每折训练 16 个布局、144 份历史，风险集 768 段含 160 个首次穿透，测试和验证各 216 段。UE 每折只用 A 训练 24 份历史，风险集 96 段含 24 个首次穿透，测试与验证各 56 段。七种分类器共 70 次拟合均正常退出，最多 45 步。另有六个闭式场景回归。所有测试和验证预测落盘后再评分。

## 运行与偏离

2026-12-21 15:17:09 至 15:43:25 UTC，共 17 个独立目录，16 个退出码 0。按设备交接时刻到整秒退出记录粗算，累计 1,181.4 卡秒，包含初始化、全部副卡核验和一次失败，不计排队。它没有衡量 CUDA 内核净时间或财务开销。双卡可重叠。原建议的 1,800 秒上限按负责人要求取消，运行入口没有按时间杀进程的逻辑。队列的 7,200 秒只限制拿到设备之前的等待，estimate 仅参与排序。OOM、非有限值、版本漂移和数据缺失仍会使运行失败。

| 任务 | 实际设备 | 历史 / 命令 | 模块计时 | PyTorch 分配 / 保留峰值 | 进程显存采样峰值 |
|---|---:|---:|---:|---:|---:|
| 开发采集 |1|18 / 36|233.86 s|20.43 / 26.53 GiB|26.94 GiB|
| 合成采集 |1|216 / 432|594.45 s|20.43 / 26.53 GiB|26.94 GiB|
| UE 采集 |1|64 / 224|209.40 s|20.43 / 26.53 GiB|26.94 GiB|
| 合成重放 |0|216 / 432|58.50 s|3.91 / 4.00 GiB|4.39 GiB|
| UE 重放 |0|64 / 224|28.15 s|3.91 / 4.00 GiB|4.39 GiB|

- 现场显存条件使采集与副卡角色对调。采集申请 32 GiB，进程 PyTorch 上限 28 GiB。重放申请 9 GiB，进程上限 6 GiB。保留全量上下文和精度。UE 先入队，主集释放后接手。估计值没有充当超时。
- s53cdev 在卡 0 发生真实显存不足。外部进程数从 1 增至 2，剩余 1.43 GiB 时申请 1.62 GiB 失败，退出码 1。保留失败目录。新建 s53cdev2 在卡 1 复核原始开发张量，之后 s53cdev3 在卡 0 补齐跨卡头部核验。没有重跑主干来替换失败值。
- 初次 UE 文件校验遇到 CRLF 行尾，原始清单和失败日志保留，另建 LF 清单复核 3,782 项通过。资产清单核对 62 项。相机坐标在采集前修正为统一的右、下、前约定。官方角度转换在 ±90° 发出警告，独立偏航复算及动作编号核对通过。
- 工程检查曾要求每个横带都有投影，UE 有 96 个长段横带不满足。按拟合前规定保留所有样本和支持数，空投影贡献为零，不填充其他视角。所有主集带均有覆盖，UE 没有整段缺失。
- 服务器从评分提交导出的干净副本在原环境和既有隔离测试依赖路径下执行完整 unittest，666 项通过，包含本轮 16 项。原有 162 项历史文件校验通过。保留分支、提交、启动脚本、签名、依赖、设备、日志、退出码、各折系数、原始概率和验证折。独立备份 13,252,986,880 字节，经归档逐项比较和 SHA-256 验收。17 份日志另存 WSL，逐份核对。

## 授权环境复核

[execute.sh](../../../experiments/E4_53_segment/execute.sh) 为项目入口，依赖私有运行根、控制器、模型资产、已核对文本缓存、UE 数据和唯一任务目录。入口使用 W、A、PY、UE、REV、TRACK，分别对应服务器项目根、冻结资产根、原解释器、UE 根、准确提交和新建跟踪目录。模型任务还需按照运行记录指定 CARD、NEED_MIB、CAP_MIB、START_MIB、ESTIMATE。禁止将私有路径、缓存、原始影像和权重加入提交。

以下仅说明如何在已具备封存特征和模型的环境复核分数。PACK 为包内 pack 目录，FEATURES 和 MODELS 分别是本次 d 与 e 任务的完整输出，两个 PIN 必须取自独立核对的 runs.csv 对应行。使用匹配的合成或 UE 组合，禁止混用。

~~~bash
export CUDA_VISIBLE_DEVICES=""
export PYTHONPATH="$PWD:$PWD/src:$PWD/E4 v1:$HY_ROOT:$NOPE_ROOT"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
out=$(mktemp -d)
"$PY" -B -m experiments.E4_53_segment.score \
  "$out" "$PACK" "$FEATURES" "$FEATURES_PIN" "$MODELS" "$MODELS_PIN"
~~~

未见证据表明本批结果可以支持零样本迁移、原生生成器主动使用或 V3 增益。不得将复算当成新的独立实验。

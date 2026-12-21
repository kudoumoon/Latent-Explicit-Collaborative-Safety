# E4.54　复算与证据索引

[研究结论](report.md) · [判据与划分](preflight.md) · [独立审查](review.md) · [运行索引](runs.csv) · [数据校验](data/SHA256SUMS) · [实现](../../../experiments/E4_54_phase/)

## 用公开数据重算

需要 Python 3.10 或更新版本及 NumPy。以下操作可在无 GPU 的机器上执行，仅读取封存表。重绘目录由系统新建。

~~~bash
cd docs/goal/E4_54
(cd data && sha256sum --check --quiet SHA256SUMS)
OPENBLAS_NUM_THREADS=1 python3 -B recount.py
dest=$(mktemp -d)
python3 -B plot.py "$dest"
cmp phase.svg "$dest/phase.svg"
cmp explorer.html "$dest/explorer.html"
~~~

[复算程序](recount.py)独立从原始分数和布局编码推回穿透标签、三段累计风险、漏放、误拒、Brier、九格三选一、48 对单路检验、两侧布局聚类区间及判据。重采样采用相同的 10,000 组布局索引，复算时改用各布局出现次数加权。复算与独立新测试提供不同层次的证据。UE 只公开地图分组统计，逐例和密钥留在受控环境。

| 文件 | 解释 |
|---|---|
| [scores.csv](data/scores.csv) | 每行一个路段。target 为首次穿透段，0、1、2 对应三个路段，3 表示未穿透。block 表示截至该段是否穿透。其余各法存条件风险，prediction 存原安全概率。empty_frame_bands 数无投影的帧与横带组合，never_projected 数整段历史都缺投影的横带。 |
| [rates.csv](data/rates.csv) · [events.csv](data/events.csv) | 各长度的累计决策和四类首穿混淆矩阵。首穿取首次事件质量的最大项，含未发生。原头不输出这一分布。 |
| [pairs.csv](data/pairs.csv) | 六个状态列均为 0.6 m 累计风险。double、lost、gained、neither 按报警门槛判断。positive 只看 M 大于零，clean 要求六种状态都判对。原头在安全概率严格低于 0.8 时报警，其余方法在风险达到 0.5 时报警。 |
| [effects.csv](data/effects.csv) · [layouts.csv](data/layouts.csv) | 沿用 E4.53 九格分解。local_ 开头的量按段计算，原头用相邻风险差，其余读出用条件风险。其余列来自同布局的两条 0.6 m 路径。成对路径按布局共享重采样。 |
| [decoder.csv](data/decoder.csv) | 每段 27 维均方误差。project 对照真实逐帧局部 RGB，residual 对照真实逐帧项与分组项之差。residual_mean 为零残差预测的误差。数值以 RGB 除以 255 后的平方为单位。 |
| [intervals.csv](data/intervals.csv) | 各法布局均值和与主方法之差。预先指定的两项主量用 double、margin 两行。解码误差差值为对齐减对照，负值有利。区间均为逐项百分位区间。 |
| [ue_by_map.csv](data/ue_by_map.csv) · [ue_decoder.csv](data/ue_decoder.csv) | 地图按原名称排序编号。身体穿透与工程余量各保留一套。signed_gap 是沿真值正确方向的风险与门槛距离，负值为越过错误一侧。恰在门槛时依各法原始判定。 |

## 冻结与环境

- [fe7ab3b](https://github.com/kudoumoon/Latent-Explicit-Collaborative-Safety/tree/fe7ab3beffbf291e0c10df070be56ffea1858ad0) 先行固定布局、对照、统计方法与结论边界。此提交只用于复制工程输入。检查发现新布局生成器漏导入 K，尚未运行新布局。
- [17e8ad5](https://github.com/kudoumoon/Latent-Explicit-Collaborative-Safety/tree/17e8ad51e59967b7e1886550f086ed76fe5ff2ae) 明确导入原相机内参，加入观察契约测试与训练折解码。合成生成与 GPU 工作沿用此提交。沿用原 HY 权重、VAE、文本缓存、Prediction 头和 E4.53 的 B33 捕获函数。13 帧原位姿、四片状态全部保留。原生提取种子 453，投影与重采样种子 454。
- [e10c185](https://github.com/kudoumoon/Latent-Explicit-Collaborative-Safety/tree/e10c1855b82b3237d57dd522ecba09c037b3e69e) 在隔离的 CPU 工作树增加核读出与跨实现检查。主读出对每一折独立封存，再读取单独的 RGB、原头对照文件。UE 的历史标签文件可供程序读取，进入监督的只有训练地图家族 A。新合成测试物理标签与读出程序分离。
- [ca01ace](https://github.com/kudoumoon/Latent-Explicit-Collaborative-Safety/tree/ca01ace371b09b712f8101152cacd913f3ec0e5d) 在新布局首例采集前固定计分程序。UE 四折仅计测试地图，验证地图不混入训练或测试。每折训练 24 条历史、96 个在险段、24 个阳性，测试 16 条历史、56 个路段。新合成训练 216 条、1,152 个在险段、240 个阳性，新测试 216 条、1,296 个路段。
- 主干读取原生 B33 和 Z，保持既有数值类型。岭回归、投影、风险读出均用双精度。GPU 关闭 TF32。使用原 Python 环境，CPU 线性代数限制线程，设置离线模式。仅在私有临时目录缓存经 SHA-256 双重核验的模型文件及旧实验快照，避免共享机械磁盘造成长时间随机读。Python 环境清单指纹、运行版本、命令行、预算、遥测、控制输出和逐项文件保留在服务器。
- 工程例采用旧开发集排序第一条。在卡 0 改用可扩展的显存分配段，输入、B33、Z、选片、两路全部候选的分数与上一轮卡 1 原始记录逐项相同，保留姿态欧拉角奇异警告。对照旧主集与 UE 共 280 条历史，B33 最大绝对差 2.78×10⁻¹⁶，Z 最大绝对差 1.34×10⁻¹⁵ 以内。动作、支持计数、图像和原头分数一致。以 CPU 正定求解器复算十套双精度正规方程，系数最大差 3.02×10⁻¹³ 以内。
- 全量导出干净评分提交，在隔离环境执行 unittest discover。677 项测试通过，含本轮 11 项。另查 162 项历史文件、62 项模型相关文件和 3,782 项 UE 文件。

## 在持有原资产的环境复现

按 [E4.53 运行索引](../E4_53/runs.csv) 找到原主集、工程集与 UE 的输入和冻结捕获。先比较封存指纹，完整保留开发与失败记录。服务器入口 [execute.sh](../../../experiments/E4_54_phase/execute.sh) 为每个命令新建输出并记录环境，要求独立任务目录。下表中目录表示对应任务的输出根。所有输入、捕获、投影、模型和标签散列均需使用本次实际生成的清单。预先保存原始分数，最终才与新测试标签关联。

| 任务 | 对应入口及顺序 |
|---|---|
| s54can、s54bcan、s54cmp | inputs canary 复制旧开发例，原 capture 在卡 0 复跑，inputs compare 核对全部输出。 |
| s54fresh、s54bnew | inputs generate 只用旧集核对不重叠，原 capture 对新 pack 全量提取。 |
| s54pmain、s54pue、s54pfresh | project 接收面板 main、ue 或 fresh，对应输入根、捕获根、捕获指纹、输入指纹。fresh 不做解码拟合。 |
| s54verify | verify 对照 s53dmain、s53due 和新投影，独立求解所有训练折方程。 |
| s54replay | 原 audit 重读已经封存的 B33，逐候选核对原头输出和重排误差。 |
| s54rue、s54rnew | reader 接收训练面板、原输入根、训练投影根和指纹。主集再传新投影根和指纹。两项均不接受新布局标签路径。 |
| s54fue、s54fnew | score 接收评估输入根、标签指纹、对应投影根和指纹、模型根和指纹。 |

## 运行与归档

2026-12-21 16:47:49–17:10:35 UTC。14 个任务均返回 0。六个 GPU 任务从设备交接至记录的整秒退出时刻共约 1,404 卡秒，计入冷启动，未计待命。GPU 0 处理工程例、主采集和原头重放，GPU 1 处理训练、UE 和新样本投影。全量采集每条历史耗时中位数 2.41 秒，实测进程峰值 22.26 GiB，最低剩余约 8.62 GiB。重放 432 组共 14,688 个候选，原分数和重排的最大差均为 0。任务结束后已核验逐卡恢复待命。未设置执行时限，排队只在 CUDA 启动前生效。

完整原始运行目录、隔离测试与准入日志按 UTC 日期在服务器项目内存档。10 张公开数据表的清单散列为 `d1d77497ff0d7a844690f81e69981d6861ae152fd034d9be0abf8e58d3edd6b4`。原始归档与运行索引另做逐文件比对和 SHA-256 校验。WSL 回收私有日志摘要，逐项核对关键证据、日志、包清单与退出码。服务器副本位于同一磁盘，完整原始张量尚无异地备份。

[UE 长动作分数交叠](ue_checks.csv)为事后复核，和原十张表分开。输入是封存的 UE 私有逐例表，由[汇总程序](ue_recount.py)核对指纹后只输出分图统计和与对齐法的判定分歧数。持有原有受控目录者可执行以下命令。公开版本不含 UE 私有单例。

~~~bash
tmp=$(mktemp -d)
python3 -B ue_recount.py "$UE_EVALUATION_ROOT" "$tmp/ue_checks.csv"
cmp ue_checks.csv "$tmp/ue_checks.csv"
~~~

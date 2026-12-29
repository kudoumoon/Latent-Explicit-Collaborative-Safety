# E4.56　证据路径与复算

[报告](report.md) · [计算定义](methods.md) · [独立审查](review.md) · [作业和封存散列](runs.csv) · [公开数据](data/SHA256SUMS) · [实现](../../../experiments/E4_56_flow/)

## 在普通 CPU 上核查

使用 Python 3.10 与 NumPy 1.26.4 可按采集环境复核。在仓库根目录运行。复算器使用本轮公开表和相邻的 E4.55 [原分数](../E4_55/data/scores.csv)和[分段分数](../E4_55/data/effects.csv)，不需要模型或网络。重新生成图和离线页使用新的临时目录，保留原图。

~~~bash
cd docs/goal/E4_56
(cd data && sha256sum --check --quiet SHA256SUMS)
OPENBLAS_NUM_THREADS=1 python3 -B recount.py
target=$(mktemp -d)
python3 -B details.py cases > "$target/cases.csv"
python3 -B details.py details > "$target/details.csv"
python3 -B plot.py "$target"
cmp cases.csv "$target/cases.csv"
cmp details.csv "$target/details.csv"
cmp evidence.svg "$target/evidence.svg"
cmp relations.svg "$target/relations.svg"
cmp explorer.html "$target/explorer.html"
~~~

[recount.py](recount.py) 核查 E4.55 的两个读出、逐例真值、分段风险和累计报警，复算分支、头、时间槽、背景交互和查询变化的加和，对照按布局配对重采样的点估计与区间。没有完整原始特征时，只能确认分项合计与表中分数相符。无法单独从公开表重建 Q/K/V、核梯度和交叉点积。原始日志和大张量留在服务器。

[details.py](details.py) 从封存表重新生成 [192 个主对照的报警与分数](cases.csv)和[事后配对分解](details.csv)。这两张表在看到主结果后整理，与原始判据分开保留。joint_product 对应两倍 order，old_anchor_singles 为两项各自先变的和。later_to_earlier 只取发送槽号更大的连接。cross_minus_round_ref 是审查时提出的敏感性展示。所有差值都先在同一布局内作差，绝对值参照跨段相加。

[交互页](explorer.html)为独立静态文件，下载后用浏览器打开。原始数值内嵌，无需联网。顶部选择模板、布局和路段。矩阵按发送列、接收行排列，可切换四个分支、两种读出及分解项。分支筛选只改变矩阵。表格中的累计报警始终根据完整的既有分数计算，单布局展示概率。默认的槽 2→1 仅作事后示例。

## 数据字典

| 文件 | 统计单位及用途 |
|---|---|
| [pairs.csv](data/pairs.csv) | 3,456 个分段历史对比。按 panel、layout、query、post、move、bg、segment 唯一。before、after 为两字母状态。left、right 为封存的 2,592 个端点下标。at_risk 为两端在该段之前均未穿透。y0、y1 表示截至段末是否已经穿透。 |
| [interactions.csv](data/interactions.csv) | 288 个同路远柱效应的背景差 r 减 X。update 与 head 分别为更新变化和读出敏感度变化。abs 前缀表示逐对取绝对值。 |
| [switches.csv](data/switches.csv) | 768 个同历史换查询对比。distance 为后段减中段，path 为本路减反路。window、head 为两项，order 是次序半差。仅 672 个双方在险的比较用于区间。 |
| [layers.csv](data/layers.csv) | 4,896 行主对照。每布局、路段和块一行，已经平均两种背景和两个方向。input 仅加一次，sum 为累加至该块的分数贡献。 |
| [links.csv](data/links.csv) | 9,216 行主对照。每布局、路段、所选分支及发送槽与接收槽组合一行。sender 和 receiver 分别为发送与接收槽。每行含全部头，条件键不归入视觉槽。 |
| [heads.csv](data/heads.csv) | 9,216 行主对照。每分支全部 16 头分别保留同槽、跨槽的权重、内容、次序以及条件项。不按样本表现选择头。 |
| [intervals.csv](data/intervals.csv) | 每个指标先在布局内平均，24 布局成对重采样，共用种子 456 的 10,000 组索引。positive、negative 按布局均值严格大于或小于零计数。各指标区间为描述性百分位区间。 |
| [audit.csv](data/audit.csv) | 每条历史的投影、逐项闭合、边际、头和分支重建误差。elapsed_from_start 为作业内累计时间。 |
| [verdict.json](data/verdict.json) | 主量、数值参照和对照复核，附两次来源求和与原生观测的闭合统计及输入散列。 |

### 如何读列

- 主对照的区间键为 `far_on`。加后缀 X、q、r 为单背景。off 表示移动后柱子位于另一路。near 或 far 加 query 表示同历史的两种查询之差。window_both 是主对照两个背景上的后段减中段，path_X 是 XX→Xq 换路。interaction 是两背景的差。主检验始终只看变速组 far_on 的 last 与 last-middle 两个 cross。
- total 为冻结 B+C 的分段 logit 差，logit_b 和 logit_c 是基准和时间修正各自分摊。start、reg、cam、mlp、round 合计为 total。taps 为 27 与 33 两块的四个注意力分支贡献。cross 和 same 是跨槽与同槽的相对消息。pool_cross 与 pool_same 是对应的公共项。再加 cond、bias、gap 才还原 taps。
- preference 与 value 的和为 cross。common_weight 和 common_value 的和为 pool_cross。same_ 前缀表示对应同槽项。order 表示两种分解顺序的半差。weight_first、weight_last、value_first、value_last 用于对照两种顺序。权重先变时，应与内容后变一项配对。共同变化项可在两个分项间转移。
- gap_ref 和 round_ref 为重建差及 BF16 层内算术分摊的绝对值之和。跨查询、路段或模板作差时，参照相加，避免相消。exchange_gap_ref 为四个交叉点积对应参照之和的一半。abs_order 等是先取绝对值再比较。每个对照只使用双方在险的配对，不能跨不同背景支持集直接相减。
- before_hazard、after_hazard 是分段风险。before_risk、after_risk 是到该段末的累计风险。delta_prefix、delta_current 的和为 delta_risk。delta_alert 是移入后的报警减去移入前的报警。以上无后缀时用 B+C，带 _b 时只用 B。

## 服务器复核

正式作业位于 research/e4-v2。每个任务用独立 tmux 会话、唯一任务号及新的 `outputs/E4_56_flow/run_*` 目录。实际命令、上游引用、环境包、设备、当前分支与提交、UTC 起止、退出码、失败信息和标准输出保存在每个目录中。原始文件不可就地重跑。[ledger.py](ledger.py) 从私有任务索引生成脱敏的 runs.csv。受控复核从实验封存目录读取，不能将本地旧工作树直接覆盖主工作区。

| 作业 | 冻结版本 | 输入与方法 |
|---|---|---|
| s56pilot | 7498fb3 | 工程试采，按清单 UID 排序首条。试采不另计布局或样本。 |
| s56warp、s56uniform | 5873007 | E4.55 已见过的两种节奏。按模板各 216 条，保留原提示、历史、原生 BF16 及种子 453，FP64 观测，关闭 TF32。 |
| s56grad | 867f990 | 使用 E4.54 已封存解码器和 E4.55 的 1,152 行训练在险集统计、权重、投影、分数及配对索引，全程无新拟合。 |
| s56unit | 51e11a0 | 在工程样本做 36 个线性伴随数值检查。随机向量种子 456，仅作工程恒等式验证。 |
| s56attrwarp、s56attruniform | 7c421cb | 读已闭合的 capture 与 gradients，复核真实端点和交叉查询。 |
| s56srcwarp、s56srcuniform | 7c421cb | 读已封存的真实张量，按布局和每两头分块，CPU 双精度，6 个 PyTorch 线程。 |
| s56analysis | 7c421cb | 连接两面板的四个封存清单，核验逐头求和，保留通过和失败对照。 |

封存入口为 [execute.sh](../../../experiments/E4_56_flow/execute.sh)，阶段由首个参数指定。需要有权读取 E4.54、E4.55 的作业索引、原始版本和冻结资产。命令中的编号与参数顺序见下方。捕获路径需要相同的软件、权重和硬件，原始隐藏态的逐元素和散列检查可能在另一个设备实现上拒绝继续。

~~~text
capture warp pilot <E4.55任务索引> <E4.54任务索引> <文本缓存>
capture <模板> full <E4.55任务索引> <E4.54任务索引> <文本缓存>
gradients <E4.54任务索引> <E4.55任务索引>
source_audit pilot <试采目录> <E4.55任务索引> <E4.54任务索引>
attribute <模板> <E4.55任务索引> <梯度目录> <正式采集目录> <flow散列>
source_audit full <正式采集目录> <E4.55任务索引> <E4.54任务索引> <flow散列> <模板> <梯度目录>
analysis <本轮任务索引> <变速归因号> <components散列> <变速来源号> <sources散列> <匀速归因号> <components散列> <匀速来源号> <sources散列>
~~~

已复原每个读出 2,592 项旧分数。最大 logit 绝对误差低于 1.38×10⁻¹⁴，概率误差低于 2.00×10⁻¹⁵，累计报警完全一致。梯度积分的向量差和分数闭合最大差低于 1.96×10⁻¹⁴。工程伴随检查最大差 1.12×10⁻¹⁴ 以内。归因阶段仍逐一检查正式输入，不用工程误差替代正式验收。

## 失败与恢复

- 初次把模型暂存到独立 NVMe 工作目录时缺少 assets 父目录。保留第一次日志，创建新的目录后重验七个文件。没有改动源权重。
- 预审发现门控传入的是 6,240 个位置，试采前改为先核验同一时间槽各位置的门一致，再按槽读取。额外查询检查的单元夹具曾假定第三行必为后段，实际夹具按别的顺序枚举。测试改为按路段字段选行，原失败记录保留。
- 首次只用 PYTHONPATH=src 在 HY 环境运行全仓回归，30 处缺 PyBullet，3 处缺 NoPeWorld，另有 3 项跳过。隔离进程加入现有 PyBullet 扩展和冻结源码，启用原 3 项测试后还缺 E4_ASSETS 等历史入口环境变量。第三次使用完整的隔离测试环境，全仓 702 项全部通过，162 项已有归档散列通过。未改动共享 Python 环境。
- 两组原始采集保留上游的 torch_dtype 弃用提示及欧拉角提示。实际废弃参数、相机和输入没有为通过本次审计而改写。

- 公开复算器初次读取 audit.csv 时，将单头误差和 heads.csv 的头编号混为整数列，解析报错。按文件区分列类型后通过。事后表脚本调用复算器时，导入模块一度把表名当作数据目录。将命令行解析限制在直接执行时。两次都只改复核工具，原始表和判据未改，错误记录另存。

## 实际执行和预算

本轮正式计算在 2026-12-22 06:03:16 至 09:56:14 UTC 之间，包含工程序列。服务端均为 NVIDIA RTX 5880 Ada Generation，驱动 570.124.06。Python 3.10.12、PyTorch 2.8.0、Transformers 4.56.0、NumPy 1.26.4。冻结环境依赖清单 SHA-256 为 `19e97fd5a8c385b961313b783133879fb2e1023f66f8d3e282da27dfd4e8c2bd`。主干及缓存身份核查见[输入定义](../../../experiments/E4_56_flow/manifest.py)和[采集实现](../../../experiments/E4_56_flow/capture.py)。

| 采集 | 卡 | 获分配后秒数 | 记录条数 | 进程峰值 MiB | 采样时最低可用 MiB |
|---|---:|---:|---:|---:|---:|
| 工程试采 | 1 | 84.404 | 74 | 16,172 | 5,404.06 |
| 变速 216 条 | 1 | 3,569.903 | 3,544 | 16,172 | 5,404.06 |
| 匀速 216 条 | 0 | 2,540.865 | 2,529 | 16,172 | 668.19 |

- 三项 PyTorch 已分配峰值均为 15,583.08 MiB，保留峰值 15,756 MiB。正式合计 6,110.768 卡秒，含试采 6,195.172 卡秒，约 1.72 卡时。卡秒按获分配到退出时刻计，含初始化、校验及写盘。退出记录精度为秒。遥测为周期采样，峰值可能遗漏采样间的短时变化。
- 卡 0 申请至获分配约 28 分 07 秒。在共享负载下，启动后有一次显存余量降到约 668 MiB，随后另一个进程从设备列表消失。没有对其他进程发信号，没有其退出记录，不能判定原因或保证没有资源影响。两项正式采集均正常结束，按卡交还项目管理服务。服务可随共享负载调整预留，未设墙钟强杀、自动重跑或下一轮任务。
- 采集和后续只读 CPU 处理使用隔离工作树。7 个 CPU 作业包括冻结评分梯度、1 个工程伴随核查、2 个逐项归因、2 个权重与内容分解、1 个终表汇总。两项来源分解分别耗时约 160 与 153 分钟，超过预估的 30–100 分钟。运行期间多项任务共读共享机械盘，调低两个归因进程的 I/O 优先级以减少争用。没有改变计算配置。
- 两套正式结果和梯度都使用预先冻结的版本。按[记录表](runs.csv)核查 10 个作业退出状态、时间、命令、依赖、硬件、日志、证据和采集遥测。主结果位于 `run_20261222_095510_898316`。原始结果收据 `result.json` 的 SHA-256 为 `ded65d62d1606f7a7b3df2701f46f8f646a8cbc77553a804e02db34d3323c5a0`。公开 [SHA256SUMS](data/SHA256SUMS) 自身的 SHA-256 为 `18a50d4b79d51943bd2305ef220c7791ea330d89bc79cc92f53e2bc3f75da7c2`。

## 逐项检查

| 范围 | 结果 |
|---|---|
| 432 条正式历史 | 末端投影最大绝对误差 1.70×10⁻¹⁵ 以内，层更新闭合 8.39×10⁻¹⁵ 以内，边际偏差 1.43×10⁻¹⁴ 以内 |
| 全头原生复原 | 单头 AV、窗口 AV、合并投影的相对 L2 误差最大值分别低于 0.00185、0.00199、0.00348。B 与 C 分开记录，单分支单读出最大相对差低于 0.00483 |
| 正式归因 | 原分数差闭合误差低于 1.50×10⁻¹⁴，交叉投影核查低于 2.27×10⁻¹⁴。积分阶数差在两个核查中均低于 7.50×10⁻¹⁶ |
| 公共复算 | 3,456 组移柱、288 个交互、768 个换查询核验。12,264 行统计区间重建最大差低于 1.78×10⁻¹⁵。独立核验途径见[审查](review.md) |
| 工程验证 | E4.56 专项 12 项、全仓 702 项均通过，已有归档清单 162 项通过。离线页在浏览器核对 288 种视图、4,608 次单元格选择和 15 种页面宽度 |

## 证据存放与恢复

服务端的活动研究工作树保留 `outputs/E4_56_flow/` 下以 [runs.csv](runs.csv) 中 run 标识命名的 10 个目录。7 个 CPU 作业的原始目录位于隔离分析树，主工作区的镜像从独立压缩包按文件清单恢复，152 个文件逐一核对。原任务指针保留原路径。论文复核需要先核对作业索引及封存散列，不能在这些目录上重新执行。

原始张量、启动命令、逐秒遥测、失败和回归日志留在服务器。备份根目录为项目的 `backups/E4_56_20261222/`。试采、变速、匀速三份采集单独压缩，按封存的 flow.json、各历史记录、原始张量与投影散列逐项回读。写入和回读的压缩包散列还需一致。每份归档以本目录的退出码、校验日志和项目控制区交接记录为准。存储层校验和独立审稿人重新计算是两件事。备份与主数据同在服务器的同一文件系统，不能替代异地备份。

NVMe 暂存的七个模型副本在全部作业结束后对照源清单重新核验，确认源文件未改变且没有打开的临时文件，再移除本轮的临时副本和临时链接。首次临时目录检查因其他挂载点不可读取而停止。限定识别无关挂载警告后，又按路径核对文件占用。冻结的源模型、链接目标、研究输出和暂存过程日志均保留。复核采集时需要从原清单重新准备独立暂存目录。

### 回归记录

本轮在服务器隔离测试进程加载现有 HY、NoPeWorld、PyBullet 与已配置的历史模块路径。使用同一套测试发现命令，未给共享环境安装包。用于核验的全仓标准输出 SHA-256 为 `f61705b87b79bef51e8fe3436aa7e1970d761b3755110a6c4a8379e43d3aced3`。

~~~bash
PYTHONPATH="src:${PYTHONPATH}" python -B -m unittest discover -s tests -p 'test_e456*.py' -v
PYTHONPATH="src:${PYTHONPATH}" python -B -m unittest discover -s tests -v
sha256sum --check --quiet docs/results.sha256
~~~

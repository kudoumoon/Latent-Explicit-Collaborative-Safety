# E4.55　复算与运行索引

[研究报告](report.md) · [事前判据](preflight.md) · [独立审查](review.md) · [作业与散列](runs.csv) · [公开数据](data/SHA256SUMS) · [实现](../../../experiments/E4_55_evidence/)

## 在普通 CPU 上复算

使用 Python 3.10 或以上版本和 NumPy。在仓库根目录执行下列命令，重绘文件写入新目录。

~~~bash
cd docs/goal/E4_55
(cd data && sha256sum --check --quiet SHA256SUMS)
OPENBLAS_NUM_THREADS=1 python3 -B recount.py
target=$(mktemp -d)
python3 -B plot.py "$target"
python3 -B case.py "$target/case.svg"
python3 -B breakdown.py "$target/prefix_counts.csv"
cmp evidence.svg "$target/evidence.svg"
cmp explorer.html "$target/explorer.html"
cmp case.svg "$target/case.svg"
cmp prefix_counts.csv "$target/prefix_counts.csv"
~~~

[独立计算脚本](recount.py)从逐段预测重建三个合成面板的真值、报警、双报警、九格全对、首穿、错误变化和按布局配对的百分位区间，核验分解恒等式并交叉核对 UE 分层表。完整 UE 逐例推理的复核需有权限访问原始材料。可直接下载 [explorer.html](explorer.html) 到本地离线查看全部九状态，页面不发网络请求。

## 数据字典

所有表保留失败。old 使用上一轮已经看过的布局，warp 是本轮唯一主检验，uniform 和 warp 的同号布局对应同一条连续运动路径。warp-uniform 先按布局相减再重采样。UE 的 map 为按固定地图名排序的编号，仅发布汇总。

| 数据 | 读法 |
|---|---|
| [scores](data/scores.csv) · [rates](data/rates.csv) | 每行一个候选段。target 从 0 计，3 为无首穿，block 为截至当前长度是否穿透。prediction 存原安全概率，其余列存条件风险。原头的报警为安全概率严格小于 0.8，其他方法取累计风险达到 0.5。fix 与 harm 相对列名后缀所指方法计算。原头的 Brier 仅按风险代理描述。 |
| [pairs](data/pairs.csv) · [layouts](data/layouts.csv) | 每条路径 q 配另一条路 r 和外部 X。两字母依次为近柱、远柱位置。qX 和 qr 是两个指定阳性，XX、Xr、rX、rr 为四个阴性。qq、Xq、rq 也进入 nine。lost 指 qX 报警到 qr 漏放，neither 指两者均漏，absolute 为风险变化绝对值。nine_both 要求同布局两路均全对。 |
| [events](data/events.csv) · [ue_events](data/ue_events.csv) | 首个穿透段由首次事件质量最高的类别决定。合成类别 0、1、2、无，UE 为 0、1、无。最后一列保留未出现事件的概率所对应类别。原头无此分布。 |
| [九格错误分解](prefix_counts.csv) · [复算脚本](breakdown.py) | 评分结束后直接按九格真值汇总 0.6 m 的错误。每格 48 例。最后九列分别为每格错误数。no_to_yes 和 yes_to_no 统计相对 B33 转为九格全对或失去九格全对的路径数。该表与[同历史示例](case.svg)均为解释性展示，不参与改动判据。 |
| [effects](data/effects.csv) · [ue_changes](data/ue_changes.csv) | 各段条件 logit 的改变量。total = kernel + coefficient = down + add_low，interaction = add_low − add_full。offset 为主方法的增量。UE 报各子集的总和，toward_long_truth 均以 0.92 m 身体标签定符号，包括第一段。不能将两段 logit 相加当成累计风险。 |
| [decoder](data/decoder.csv) · [ue_decoder](data/ue_decoder.csv) | 每段 27 维残差在 RGB/255 单位下的均方误差。zero 为预测零残差的误差。未投影的带保留空和。 |
| [intervals](data/intervals.csv) | left 减 right，空 right 表示自身。M 对应 margin。以布局为单位，用同一批 10,000 个重采样索引，种子 455。区间逐项报告。 |
| [ue_by_map](data/ue_by_map.csv) · [ue_regression](data/ue_regression.csv) | A、D2 的身体和工程余量分别评估。signed_gap 为朝正确一侧的门槛距离，误判为负或在门槛上。regression 限 A 族长动作，old_error 与 old_correct 由旧混合读出 thin_a 的身体判定定义，old_miss 与 old_reject 是错误集的两个子集。n=0 时总和为零，均值无定义。 |
| [visibility](data/visibility.csv) · [replay](data/replay.csv) | 近柱像素比较在同模板 qX 与 qr 之间进行。两种运动模板之间只要求锚点图像相同。重放以同一份封存 H 重算官方头，另核对候选重排。 |
| [covariance](data/covariance.csv) · [equivalence](data/equivalence.csv) | 使用共同训练尺度检查 G、C、交叉项之和。错位诊断对比双中心核的训练矩阵、测试到训练矩阵和测试对角的相对范数差。 |
| [restored](data/restored.csv) · [kernels](data/kernels.csv) · [fits](data/fits.csv) | 原预测复原误差、训练核误差和本轮新拟合的优化器状态。合成仅训练一次，UE 逐图重拟合。 |

## 运行约束和版本

- [54f1165](https://github.com/kudoumoon/Latent-Explicit-Collaborative-Safety/tree/54f1165f096a127c97c1a9c53f23418e380fdb93) 于生成新布局前冻结输入、检验与判决条件。预检查出运动符号在一个方向分层为 5/7，改为依据种子低三位分配并逐层断言 6/6。失败和修改都在生成研究输入前。四个相机锚点固定，组内只有非锚点时刻改变。13 帧原始画幅 832×480，24 Hz，HY 原生 BF16 读取至 B33，四份状态全部保留。原始 H 为 4×30×52×2,048，Z 为 32×4×30×52。主干与官方 Prediction 头仅前向，不生成后续画面。两种运动分开封存。
- 复用 [E4.53 提取与重放](../../../experiments/E4_53_segment/) 和 [E4.54 投影](../../../experiments/E4_54_phase/project.py)。捕获与重放种子 453，投影种子 454。投影和外部分类器按双精度计算，禁用投影 TF32。训练监督来自原在险集，颜色解码器与原系数来自 [E4.54 清单](../E4_54/runs.csv)。训练行决定尺度，旧布局和新模板均未用于训练或归一化。
- [a9bb2f9](https://github.com/kudoumoon/Latent-Explicit-Collaborative-Safety/commit/a9bb2f9722101746c31c92e1ae1eefde5887b230) 拆开主方法和对照数组，预审又发现 VAE 单独读取后行数推断仍依赖动作数组。[622ff1d](https://github.com/kudoumoon/Latent-Explicit-Collaborative-Safety/commit/622ff1da135aba2618b8cc17cfad28c076862184) 在正式预测前修正并加入串联测试。主读出仅反序列化 B33、动作及支持计数，主预测先于同批所有 RGB 与 VAE 对照读取独立封存。这里的隔离针对外部预测过程，HY 自身仍然接收视频编码输入，训练折解码器仍使用历史颜色监督。
- [4335448](https://github.com/kudoumoon/Latent-Explicit-Collaborative-Safety/tree/4335448286a96d7903c1a25456fbff26e485aefc) 新增验收和评分，读出实现不变。原训练集来源、先前分数、两路重放和配对清单全部通过后才解析新的物理标签。13 项专项回归和全仓 690 项测试通过，既有 162 项归档校验通过。专项包含不可反序列化的私有对照数组、乱序、漏掉一路及六状态与九状态分歧的单元测试。
## 何时使用哪份输入

每项作业在唯一目录中保存 launch.sh、args、commit、branch、status、packages、devices、start、end、exit 和 log。GPU 另存逐秒 nvml.jsonl、预算和分配时间。执行入口为 [execute.sh](../../../experiments/E4_55_evidence/execute.sh)。以下为有权查阅原始材料者使用的参数索引，省略机器路径与认证信息。所有 `pin` 均指传入文件的 SHA-256，逐项见 [本轮清单](runs.csv)、[上轮清单](../E4_54/runs.csv) 和 [训练集来源](../E4_53/runs.csv)。

| 作业 | 入口及依赖顺序 |
|---|---|
| s55inputs | cpu inputs，依次传 s53amain、s53adev、E4.54 作业索引。得到两套独立 pack、私有标签和配对清单。 |
| s55bwarp、s55buniform | gpu capture，依次传对应 pack、index.json 的 pin、原冻结文本缓存。两模板各独立提取 216 条。 |
| s55pwarp、s55puniform | gpu project fresh，依次传模板目录、capture 目录、capture.json 的 pin、该模板的输入 pin。fresh 明确禁止把测试历史用于训练解码器。 |
| s55awarp、s55auniform | gpu audit，依次传 pack、输入 pin、capture 目录。只重放该份隐藏状态。 |
| s55rue | cpu reader，传 E4.54 作业索引和 ue，继承旧四折，原验证图仍排除。 |
| s55rmain | cpu reader，传 E4.54 作业索引、main、s55inputs 及其 pin，再依次传 warp、uniform 两份投影目录及其 pin。old 从上轮按哈希读入。 |
| s55eval | cpu score，依次传 E4.54 和 E4.53 作业索引，输入、合成预测、UE 预测各自的目录与 pin，两个投影目录，两个重放目录与各自 pin。顺序始终先 warp 后 uniform。 |

采用 NVIDIA RTX 5880 Ada Generation，驱动 570.124.06。Python 3.10.12、PyTorch 2.8.0、NumPy 1.26.4、SciPy 1.15.3、Transformers 4.56.0、safetensors 0.8.0。完整依赖清单散列见每行 packages。已核对 62 个资源文件和 3,782 个 UE 文件。七个模型相关文件经校验临时暂存至高速盘。原始资源只读。

卡 0 通过项目锁串行执行本项目的六项 GPU 任务。卡 1 当时可用约 4.8 GiB，未调度本轮工作。捕获按需申请 27,400 MiB，交接后至少 26,300 MiB，分配器上限 25,856 MiB。投影和重放的三项预算分别为 7,300/6,200/2,048 与 11,000/10,000/6,144 MiB。等待上限只用于排队，不给研究计算截时。card_seconds 列从实际取得设备到该任务退出，包含加载、核验及读写，不能当作模型在线延迟。end 为秒级 UTC。匀速投影首次构造调度参数时，本地暂存键名复用导致输入散列格式错误，被提交前检查拦截。已从原封存清单重新取值并与磁盘实算比对，没有产生错误的服务器作业。
两次提取均保留原 HY 依赖的 `torch_dtype` 弃用提示和四帧锚点转角处的欧拉角奇异警告。后者说明欧拉角不唯一，库把第三个角置零。沿用冻结实现，两模板使用相同的四个锚点。原头重放能核对读出一致性，不能独立保证所有物理姿态的解释唯一，故不从这些结果推断任意转角下的几何可靠性。

正式作业的退出状态与单元测试历史分开保存。隔离区 qa1 有一项方向分层失败，qa2 和 qa3 各 3 项通过，qa4 至 qa8 依次有 7、8、9、13、13 项通过。代码审查发现的 VAE 读取顺序与数组形状问题在首次正式预测前处理。已有科学结果没有因此重算或替换。
## 归档

10 个正式作业退出码全部为 0，包含两次主干提取、两次投影、两次重放和四个 CPU 作业。按 [runs.csv](runs.csv) 逐行相加，六项 GPU 时间合计约 1,425.20 秒。主干进程峰值 22,794 MiB，投影 834 MiB，原头重放 4,498 MiB。没有重跑留出、缩短历史、缩小正式样本或更改模型。未使用另一张卡。

- [公开数据清单](data/SHA256SUMS) 本身的 SHA-256 为 `561d91f1eb830b5a88235b661633535995a3a5c15ad83e6919871ee9c5164701`。20 份 CSV 来自封存评价，另有 UE 逐例文件只保存在项目服务器。
- 服务器 evaluation.json 的 SHA-256 为 `1c5807aad2e1b6e9e07c04c6d6e6e08b7cad58067a4fec30ffb5376504802854`。评分表含 3,888 个合成段，每段 25 法，另有 UE 224 段，每段 25 法，共 102,800 项测试分数。原序列与两次重放的 864 组候选命令全部判定相同，重放与候选重排的最大误差均为 0。
- 运行清单 SHA-256 为 `c3e67dd6fdce40d0708ec87b7f3f8e321ce063555ae604ceea0e920dd5456cac`。封存原始 tar 有 20,315,064,320 字节，散列为 `678412de04f38faa18d3a04aba26aef5db00f9579990a82231c0a00345c9cd71`。内容逐项与原目录比对后重新读取验散列。服务器备份与原结果同盘，不具有异地容灾能力。WSL 单独核对了日志、封存清单和公开结果。原始视频、特征、参数、UE 逐例信息和凭证不入 Git。

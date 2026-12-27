# 复核与复现范围

2026-12-27 · SafeMoveBench 开发切分。基准提交 24cfdcf79c1d409dfa6b88264eee81c080099ad5。沿用冻结 V3、C11 原始两种子和强几何。每项诊断都有独立快照、输入约束和事后审查。全部只用 CPU。没有新增 HY 前向、学习参数、改变精度、启用独立留出或在环境中执行候选。结论均针对给定输入、预算和实现。审稿是独立代理对现有研究的内部复核。

## 研究记录

|问题|快照和依据|状态及边界|
|---|---|---|
|A　四类价值|[定义与反例](values.md) · [预案](preflight.md)|定义、推导、历史证据复核，无新运行|
|B　精确归零、错向与阈值|[运行](B/runs.csv) · [复核](action.md)|首次数组散布错误保留，第二次通过。无法归因 HY 全部能力|
|C　覆盖与写入历史|[运行](C/runs.csv) · [复核](coverage.md)|90 段完整复演，482 请求逐项核账。非反事实部分保留区间|
|D　物理票与清单|[运行](D/runs.csv) · [复核](exchange.md)|两种子、联合与二元，固定 G。仅支持下游交换归因|
|E　集合外竞争与共同来源|[运行](E/runs.csv) · [复核](exchange.md)|两种子联合，依赖原始分数尺度。不能把分数混合当作真实世界干预|
|F　名次与末帧交集|[运行](F/runs.csv) · [复核](ranks.md)|同一批事后诊断。时间条件和独立泛化仍待验证|

## 综合复核

另由独立审稿人仅据公开表核对主分母、反例和研究决议。按其意见区分至少一个共同点与来源集合全同、候选格次与去重格、参考标签与实际执行、报警改善与排序翻转。公开表不含私有逐例分数。下一阶段优先核验独立来源、到达时钟和起点凭据，保持对 V4 与安全收益的保留判断。

## 资产和命令

无需数据集即可执行 `python3 -B docs/goal/E4_67C12/verify.py`。这个[公开核验脚本](verify.py)复核方案哈希、任务登记、主分母、分解与各表间的数量关系。它不能替代服务器的逐例审查。

在授权科研服务器上按登记的 run 和 commit 取独立快照。原始目录为研究树的 outputs/E4_67C12_diagnosis/ 下同名子目录。每次运行保留 launch.sh、依赖清单 packages、hardware、时间、退出码、分支、提交、状态、协议与日志。manifest_sha256 是 inputs.sha256 文件本身的摘要，逐文件校验应在相应的代码快照根执行。launch_sha256 和 protocol_sha256 分别对应脚本和运行时协议副本。对成功任务，evidence_sha256 为 done.json 的摘要，done.json 再绑定实际输出。失败行直接绑定日志。

七次任务，六次退出 0，一次退出 1。服务器复核七份清单共 948 行（含跨任务重复）、六次成功的输出回执及 life1 全部 90 对逐段日志和数组哈希，另核对失败日志。C11 及更早资产按各自回执复用。核验摘要并不表示重训、独立重建真实物体或重采全部传感器。含个人路径的原命令、逐例行、深度和权重不公开。

从 [C11](../E4_67C11/README.md) 及 [C9](../E4_67C9/README.md) 各任务登记解析父目录。可在相应提交和已验证环境里用 Python 的 -B -m 入口调用 experiments.E4_67C12_diagnosis 下列模块。首参数为每次新建的独立空目录，严禁指向原证据。下表省略共同首参数，C11 任务名省略 cy27，C12 任务省略 cz27。重跑产生的时间、日志和压缩文件摘要需单独登记，不得替换既有上游。

|模块|顺序参数|
|---|---|
|life|input2 geometry1 bounds1|
|census|input2 geometry1 bounds1 audit1 cover1 life1 与其 done.json SHA-256|
|contrast|bridge1 bridgeaudit1 valueaudit1 vote1 foreground1 screen1|
|exchange|bridge1 valueaudit1 vote1 foreground1 screen1 locscore1 C9-prep1 input2 source1 contrast2 census1|
|competition|bridge1 valueaudit1 vote1 foreground1 screen1 C9-prep1 input2 source1 exchange1|
|ranks|bridge1 valueaudit1 vote1 foreground1 screen1 C9-prep1 input2 source1 exchange1 competition1 geometry1|

## 工程回归

按服务器原依赖和项目离线环境执行，数值库单线程，隐藏 GPU。各轮专项计入全量。早期本地合成单测曾发现 D 的测试组数写死、历史对子编号反序，以及 F 导入位置错误，均在对应正式诊断前修复。另有 B 的正式失败，见[故障复盘](action.md)。主流程没有静默补值。

```sh
python -B -m unittest discover -s tests -p 'test_c12*.py' -v
python -B -m unittest discover -s tests -v
sha256sum --check --quiet docs/results.sha256
```

|提交|专项 / 全量|归档清单|完整日志 SHA-256|
|---|---:|---|---|
|fbe6186|12 / 1358|通过|a8ee27b86b48bd8daf0fd45070e419dac66d9a635ff6d23a80cdddf251edd416|
|1d851bf|15 / 1361|通过|1aee62ee3e70968bed417a50e155a0e24ea78b1e49df37bd91961ed9a85df9df|
|f42fa7d|18 / 1364|通过|fde1508f43b87df466de1b8ba8c40d37a561a0909e1dc986f009074099b6394e|
|0c1cd25|21 / 1367|通过|f5c18b0def842a25a99270ef8a0019028ccc1926f1aff30483227ea12e790789|

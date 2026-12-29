# E4.61 复核说明

[运行清单](runs.csv) · [预先指定方案](preflight.md) · [实现](../../../experiments/E4_61_exchange) · [B1 显式实验](explicit.md)

从项目研究分支根目录复算公开表。需要 Python 3 和 NumPy。检查数据哈希、与 E4.60 逐例对应、地址锁定和禁读规则，再重算分层、风险和 24 布局配对区间。浮点数绝对容差 1e−12，离散值严格一致。

```bash
set -e
(cd docs/goal/E4_61/data && sha256sum --check --quiet SHA256SUMS)
python -B docs/goal/E4_61/recount.py
```

原始传感器、QKV、特征、模型参数及逐秒显存日志在服务器。公开表复算不涉及重新提取或拟合。服务器每个步骤经独立 tmux 作业调用 `experiments/E4_61_exchange/execute.sh`，使用空的新目录、启动时冻结的提交和依赖指纹。实际参数、UTC、退出码与控制台记录均在 `outputs/E4_61_exchange/<run>`。同一轮中新提交的 B1 与训练文件未改变进行中的提取程序。GPU 1 由项目服务交接给提取与拟合，CPU 执行索引诊断及独立回放。

|步骤|绑定输入与输出|
|---|---|
|s61extract|E4.55 封存作业登记与 E4.56 两个完整 HY 缓存。432 个 UID 逐一核验原始 QKV 与相机输入。投影前后顺序和网格汇总抽查最大绝对偏差 2.23×10⁻¹⁶ 以内。只校验代数实现，8 维压缩的内容损失未知。|
|s61bench|E4.59 s59prep2、s59train 和 E4.60 s60train2。读取旧折外定位器，不使用本轮模型。选择后保存 locked.json，再解封独立计分。|
|s61train|首次进入折检查时错误地将 72 个偶数行与 143 个连续行比较，数组无法广播。退出 1，没有拟合或预测。对应 s61verify 等待进程依规结束，未创建验证运行。|
|s61train2|修正为偶数行与相邻奇数行逐对验证，同时覆盖训练和测试集合。复用相同的 s61extract 哈希、s59prep2 观测与 s57prep 的 test0 特征。加全量六折与破坏配对单测，未改样本、标签、初始化、模型或评价。|
|s61verify2|使用 s61train2 权重和归一化参数，用 NumPy 和 SciPy 按测试折重算输出。先保存 predictions.csv 和 address.csv，再读取实际深度核对每个选定块。输出 cases.csv 和 cross.csv。|

GPU 提取和拟合预算为申请 12 GiB、PyTorch 上限 8 GiB，未设置超时。主干张量按原归档读取，计算为 FP64。计时含缓存读取与校验，不可作为在线时延。表内空值表示没有相应观测，−1 地址表示无可读源。直接见证及全表监督均使用小于 −0.001 m 的严格物理阈值。反事实比较只读取已给定的轨迹和历史，不构造生成世界的新未来。

另有一次训练接口单测因交换操作写死了 300 块而在 5 块夹具报错。修正仅交换路线轴，保留失败日志 testtrain.log 与修复后日志 testtrain2.log。运行控制区保留两次回归和所有分步记录。

监督样本与评价样本按母布局隔离。历史特征预处理沿用 E4.58 的旧域变换，再在各折内中心化。两种运动节奏不分折。已有开发布局已多次使用，区间描述当前折外结果，不能推断独立泛化。

CPU 独立实现核对 120 组分数，最大绝对误差 4.452×10⁻¹⁴ 以内。修正后 19 项专项测试、全库 743 项及 docs/results.sha256 校验通过。已在原始开发表完成后进一步分解逐例找回、丢失与方法重合。这些事后描述见 [paired.json](data/paired.json)，可用 `python -B docs/goal/E4_61/paired.py | cmp - docs/goal/E4_61/data/paired.json` 核对。主表 [summary.json](data/summary.json) 的 Locate 无独立风险，漏报内定位分母配对使用独立 Risk。J 的历史定位数据见 E4.60。

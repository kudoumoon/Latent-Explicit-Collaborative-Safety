# E4.68-H　复现与审查

[主报告](README.md) · [18 项任务与提交](results/runs.csv) · [参数顺序](results/commands.tsv) · [工件哈希](results/manifests.json) · [代码](../../../experiments/E4_68H_relations/)

## 公开核验

从研究仓库根目录执行。使用 Python 3.10 或兼容版本，不关闭断言。只复算公开汇总、输入引用、拟合轨迹、候选守恒、上界和结果校验值。无需下载模型或训练资产。

```sh
sha256sum --quiet --check docs/goal/E4_68H/public.sha256
python3 -I -B docs/goal/E4_68H/verify.py
```

仓库包含每轮模型训练轨迹和评分汇总。私有历史帧、标签、候选地址、逐例数组及权重留在受控服务器。独立审稿人可读本地汇总和代码，逐例表由主执行者在授权服务器另行用 [private.py](private.py) 复算。共核对原始特征交换 2,148 行、复位 5,304 行、两套来源记录 2,652 行、预警 1,326 行、共享选址 78 行及单动作请求 2,652 行。

## 训练和回放

按 [运行清单](results/runs.csv) 使用每次的代码提交。CPU 运行评分与几何，训练和局部干预使用单张 RTX 5880 Ada，Python 3.10.12、NumPy 1.26.4、PyTorch 2.8.0、SciPy 1.15.3。设置 PYTHONHASHSEED=0，CUBLAS_WORKSPACE_CONFIG=:4096:8，单卡可见，BLAS 单线程。训练学习读出，保留 F 的冻结原始 HY 特征。三种子 6801–6803，四折按母组隔离。H1 五臂共 60 次，H2 五臂 60 次，H3 四臂 48 次。没有将失败残件计入 168 次完整拟合。三次完整训练任务的 PyTorch 峰值分配分别约 9.57、9.55、9.54 GiB。数据读入、等待和热缓存时间不能作为在线性能。

1. 按 [F](../E4_68F/results/runs.csv) 与 [G](../E4_68G/final/results/runs.csv) 还原同一上游资产及目录。F3 指已核验的训练交接包。f68、g68、h68 前缀都是清单里的任务别名。只使用对应成功任务。逐个校验输入版本，禁止把另一轮重训的同名文件直接替换成冻结引用。
2. 在相应研究提交下运行 `python -B -m experiments.<package>.<module>`，按 [commands.tsv](results/commands.tsv) 展开位置参数。OUT 为新建、未使用的输出目录，任务别名替换为该任务的输出目录，保留文件后缀。先完成 fit 与 tiles，随后 evaluate、surface_swap、scope、events、replay、complement、second、bridge、selected。重放采用 h68events2 和 h68bridge2。历史失败仅作故障记录。启用项目的只读数据路径、冻结依赖、调度器与环境绑定后运行单测。最后一轮 38 项专项及 2,274 项项目测试均通过，[原始计数](results/h68test5.txt)。
3. 运行目录之外的备份根下，每个任务有 manifest.sha256 与 files 子目录。私有环境下可将变量指向已授权的备份根和 F 的目标文件。核验现有结果无需重新训练。

```sh
D=docs/goal/E4_68H
python3 -I -B "$D/private.py" "$BACKUP" --public "$D/results/manifests.json" --all
python3 -I -B "$D/cross.py" "$BACKUP/h68scope1/files" | diff - "$D/cross.json"
python3 -I -B "$D/margin.py" "$BACKUP" "$F_TARGETS" | diff - "$D/margin.json"
```

分差为审稿后事后复算，使用冻结的三种子预测。没有调整选址、阈值、权重或复核预算。公开归档由 [export.py](export.py) 从已校验的回执目录导出到新的空目录。实验原件与同机独立副本逐文件比对，18 份清单共 495 项。临时高速缓存仅用于原始特征的重复读取，核验后清除，源数据保留。

## 两次中止均已保留

- **h68events1**　重放 H1 时将 39 个样本重新分批，绝对差超过 0.00001。保留 5 份未完成任务中的读出，排除本次成绩。h68events2 按 H1 完整折重放，要求逐元素一致。第 0 折种子 6802 另重现旧分批，HY 状态最大差 0.0000123978，12 项超差，运动量最大差约 0.000001479。
- **h68bridge1**　两套四址存在交集，离线上界计算错误地把跨池重叠当作池内重复而中止。h68bridge2 分池校验后逐动作取并，不放宽每次实际四址互异的条件。失败和成功任务的六臂预选计划文件 SHA-256 相同。两次中止都没有覆盖已有输出。

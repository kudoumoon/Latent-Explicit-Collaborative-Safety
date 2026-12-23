# E4.62　复算与运行边界

## 从公开逐例表复算

在完整研究分支根目录运行，使用 Python 3.10 及以上和 NumPy。清单检查需要未改变的文件字节。历史版本核验另需对应 Git 对象。

```bash
python -B docs/goal/E4_62/verify.py
python -B docs/goal/E4_62/recount.py
python -B scripts/check_spatial_memory.py V3
python -B scripts/check_spatial_memory.py E4.62-conflict --archived
```

[复算代码](recount.py)按 case 编号关联 C1 传感器与真值、[静态和移除物理表](data/physical.csv)、[地址与各折概率](data/addresses.csv)、[一次回读间隙](data/gaps.csv)。case 等于 6×历史编号加 3×方向编号加长度编号。长度顺序 0.4、0.6、0.8 m。物理表中 removed=1 表示重新渲染的移除组，其真值在独立场景求交中逐项断言为 FREE。地址 −1 及空间隙表示未请求回读。命中要求间隙小于 −0.001 m。free_ 前缀指不限冲突目录的地址搜索。未决不是正确放行或正确拒绝。见[汇总](data/summary.json)及[校验清单](data/SHA256SUMS)。

## 从原始资产复现

[作业登记](runs.csv)逐行给出实际提交、UTC、环境和原始清单指纹。原始目录为 `outputs/E4_62_conflict/<run>`，保留 launch.sh、args、status、branch、commit、packages、devices、log、start、end、exit、done.json 与各自输出。GPU 另存 budget 与 nvml.jsonl。每项任务使用独立目录，固定版本的[入口](../../../experiments/E4_62_conflict/execute.sh)按下列顺序调用。旧提交和完整输入需按运行号恢复，不能重用已经启动的目录。

|作业|输入与调用方式|
|---|---|
|s62prep|prepare 逐一核验 C1 旧深度和历史，导出 RGB、位姿与轨迹轴。|
|s62hy|capture 使用 s62prep 目录和回执摘要、原 E4.52 输入包、E4.61 的 run_20261223_043157_284765 投影。HY 种子 453，投影种子 461。|
|s62phys|physics 只跑显式静态与移除，随机对照种子 462。|
|s62norm|evaluate normalize 依次读取 E4.54、55 作业索引，E4.59 的 run_20261223_025112_157968，E4.61 的 run_20261223_043157_284765 与 run_20261223_050037_629574。|
|s62score|evaluate score 读取上述作业索引和完整 HY 回执 SHA-256，核验原始数据、折模型和每组采集文件。|

公开核验覆盖表间关系、回执和数字，不能从表格重建原生特征或缺失的模型资产。HY 权重、完整特征数组、私有路径及日志留在服务器。未运行 UE、新训练或候选执行。

事后分析从已归档的显式输出提取 252 行来源位集，命令为 `python -B docs/goal/E4_62/extract_masks.py <s62phys输出目录>`。每行按 300 个地址的原序用 NumPy packbits 编码，末尾补零。allowed 指可选地址，witness 仅供离线复算该集合内的历史穿透命中。位集未返回评分器。hy_records.jsonl 按输入摘要排序，逐行保留采集元数据字节，verify.py 检查每行与原始回执的绑定。

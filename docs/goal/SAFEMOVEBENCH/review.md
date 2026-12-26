# SafeMoveBench 接入审查与复算

[接入报告](README.md) · [研究复盘](retrospective.md) · [读取说明](usage.md) · [事前口径与修订](admission.md) · [运行清单](runs.csv)

**审查结论　通过开发接口验收。** 该结论覆盖读取边界、清单对齐、解码验收和已有表格清点。没有复核全量物理真值，未验证模型性能、V3 在新时空网格上的有效性或部署安全性。新任务仍待研究负责人决定。

## 独立检查如何改变了方案

1. 开发清单独立复算按冻结、连续动态和反事实的源表重新计数，核对八个协议与划分组合。主分支 F5、F6 的开发母组按已核实的许可表分别为 34、32。组复用必须保留，物理标签不能直接传入工作进程。
2. 工程审查指出，反事实动作库的排列可能泄露组身份，仅靠标签不入模不足以隔离。补入单动作投送和候选向量真实角度、长度与排列核对，首次反事实解码前将抽查扩大至 107 组。已用命令行管道从开发清单调度单条输入，收到 49 × 360 × 624 的 RGB-D 观测与 1 × 121 × 4 × 4 的计划，没有收到完整动作库。调用方仍须在独立环境运行模型，不能共享标签目录、调用参数和其他分支。
3. 完成后另设独立审查，复核已退出的五个任务、代码摘要及逐条记录。107 个反事实组各有三种完整 RGB 指纹和三种深度指纹，同组相机、时间、动作与计划一致。审查指出全场分数与正前方向先验相乘即可制造貌似合理的动作差分。追加[非原动作清点](support.py)并由审查方直接依原编号独立重算，训练与开发各项一致。这是事后计数，未评测任何模型。
4. 工程抽查的成功不能代替全部原始文件解码。没有观察到五项任务中的解码失败。总表动态登记错分、揭示前不可辨认、原历史缺证、接触不确定性与方向不平衡均保留。单动作接口不能在进程内防御可自行访问原始库的调用者。

## 可复核证据

- 主任务、受控复看、连续动态与清单统计在 `9f46296` 上完成。反事实用独立工作树 `bd17234`，更新前后统计口径一致。主工作树在原作业结束后才快进。每个任务独立 tmux、单线程 CPU 环境，GPU 不可见，确定性清点。任务日志、环境、提交、命令、状态、输入摘要、逐请求数值摘要与退出码保存在原始运行目录。五项均退出 0，未以重复读取计新增历史。
- 两轮专项 / 全量测试分别是 13 / 1,025 和 15 / 1,027，均通过并核验原有 `docs/results.sha256`。专项包含于全量。后一次回归日志 SHA-256 为 `920af8fa334f000999419150d26640b71abcce4c6e1cfb831d1d26f5dc9717f9`。
- [任务登记](runs.csv)的 run 相对服务器研究树 `outputs/E4_67_SafeMoveBench/`。[逐通道摘要](checks.json)直接来自五份 summary.json。每项结束后生成独立文件清单并复验。下方复算脚本按原提交读取已登记输入源码，校验封存文件，逐请求重算题量和分层，另算母组、场景与协议的交集。使用含原提交的 Git 工作树。
- 供应方索引依据为 `tables/paper_access.csv`、`tables/v11_crosswalk.csv`、`catalog/tiered_registry.csv`、`dynamic/diverse/catalog/eligibility.csv` 及 `dynamic/counterfactual/catalog/`。原有 HY 和 LingBot 结果取自 `dynamic/counterfactual/report/gpu0_empirical_summary.csv` 和配套说明，未读取留出观测。旧档审计与许可范围由上一次服务器交接保留。旧审计无需在新任务中重新打开。
- 全部 107 个反事实输入的 SHA-256 是此次在服务器建立的本地快照，按照已锁定分组表中的训练和开发行序保存。单纯哈希一致只能确认与本次快照相同。冻结版读取器及清单、连续动态合格清单和数据哈希表分别按模块核验。

<details><summary>服务器复算命令</summary>

在研究工作树根目录使用已验证的 Python 环境。设置 SMB_ROOT，原始样本不离开授权目录。

```bash
set -eo pipefail
export PYTHONPATH="$PWD:$PWD/src" PYTHONDONTWRITEBYTECODE=1
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
doc=docs/goal/SAFEMOVEBENCH
python -B "$doc/recount.py" "$doc" outputs/E4_67_SafeMoveBench "$SMB_ROOT"
python -B "$doc/support.py" "$SMB_ROOT" | cmp - "$doc/support.json"
python -B -m unittest discover -s tests -p 'test_smb*.py' -v
```

完整开发接口验证入口为 [verify.py](../../../experiments/E4_67_SafeMoveBench/verify.py)。服务端封存的 launch.sh 含原调用参数与实际环境。若将来重新验收，每条命令都使用独立空目录。catalog 为清单复算，main、f1_control、diverse 按已登记的分层取整组，counterfactual 单独加 `--full`。不得将原运行目录作为输出。

```bash
out=$(mktemp -d)
python -B -m experiments.E4_67_SafeMoveBench.verify "$SMB_ROOT" "$out" catalog
```

</details>

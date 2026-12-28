# C25 · 运行与复核

## 公开检查

在研究分支根目录运行 `python3 -B docs/goal/E4_67C25/verify.py`。Python 3.10 以上，仅用标准库。检查公开目录清单、脚本版本、权重登记、回执、结果摘要、对照分母和成本账本。公开检查不接触服务器原始数据，不能代替独立重训。

[运行表](runs.csv) 记录设备、UTC、提交、退出码与文件哈希。[命令表](commands.tsv) 包含按时间排列的模块和参数。[主方案](protocol.md)、[补种与射线核查](replication.md)、[停查](stopping.md)、[逐请求验收](demo.md) 分别记录各步可使用的信息。训练回执为原始 done.json 加 checkpoints 字段，来自 training.json。训练简表给出首末轮、每轮分母和配置。完整权重、审计数组、逐例记录、命令、原始日志和依赖在服务器同名运行目录，另有同机备份。

## 已训练模型的单请求入口

在项目服务器 E4 v2 研究工作树根目录，使用 Bash 和既有 HY Python。设置 PY 为该解释器。先做只读推理。下例选取布局相同的静态历史和移动历史，并切换方向。动作编号依次为侧 0 和侧 1 的 0.4、0.6、0.8 米，历史编号从零开始。

```bash
set -eu
export PYTHONPATH="$PWD:$PWD/src:$PWD/E4 v1" PYTHONDONTWRITEBYTECODE=1
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY=python
I="$(cd ../workspace/incoming && pwd)"
Z="$I/e467c25_20261229"
A=$(cat "$Z/jobs/c25a1/run")
C=$(cat "$Z/jobs/c25c1/run")
CACHE=$(cat "$Z/jobs/c25bank1/run")
F=$(cat "$I/e467c14_20261227/jobs/cu27field1/run")
B=$(cat "$I/e467c15_20261227/jobs/cv27tokens2/run")
P=experiments.E4_67C25_response
pin() {
    awk -F, -v id="$1" '$1 == id {print $NF}' docs/goal/E4_67C25/runs.csv
}
demo=("$PY" -B -m "$P.demo" --model "$C" --cache "$CACHE" --pin "$(pin c25c1)")
"${demo[@]}" one 49 4 --center
"${demo[@]}" one 55 4 --center
"${demo[@]}" one 55 1 --center
"${demo[@]}" one 34 5 --center
"${demo[@]}" one 55 4
```

默认自选首址，首空后用条件次址和条件 q 触发。`--center` 固定首址，`--static` 固定第二址排名，`--initial` 用更新前的第二址分数判断是否购买。模型按各段历史所属布局族取相应的折外权重，不能把任意一折当通用模型。`demo` 按已购买的位置和长度读取封存的核验点数，输出原决定、候选动作、风险、所查块、点数和回放结果。它不发送真实动作。

## 独立风险与物证提名

```bash
"$PY" -B -m "$P.serve" c5 --model "$C" --cache "$CACHE" --pin "$(pin c25c1)" \
    --history 55 --action 4
"$PY" -B -m "$P.serve" cf --model "$A" --bank "$B" --field "$F" --pin "$(pin c25a1)" \
    --history 61 --action 33 --replies CHECKED_MISS
```

`serve` 不读取当前动作的评价真值。CF 可改用 `--dxz` 两个水平位移分量。`--replies` 仅注入假设回复，不能拿它生成真实实验结果。编程调用 `Review.request` 和 `Review.accept` 时，由调用侧提供 UNKNOWN、CHECKED_MISS、REFUTED 或 PROVED。两次尝试为上限。`serve` 只输出风险及物证建议，`demo` 另演示协同决策，二者均不修改历史。

## 复算已封存的事后排名

```bash
CF=$(cat "$Z/jobs/c25pairs1/run")
"$PY" -B docs/goal/E4_67C25/withdrawals.py "$CF" | diff - docs/goal/E4_67C25/withdrawals.json
D=$(cat "$Z/jobs/c25demo1/run")
"$PY" -B docs/goal/E4_67C25/ranks.py "$D/replay.json" | diff - docs/goal/E4_67C25/ranks.json
```

第一条从主种子的封存数组中提取所有首空后撤警项。第二条先核对回放哈希，定位全查能够补救的动作，再读取已有分数的全池名次。只解释已经发生的比较，不重新确定在线参数。

## 训练与归档

环境为 Python 3.10.12、PyTorch 2.8.0、NumPy 1.26.4、SciPy 1.15.3。GPU 为 RTX 5880 Ada，CPU 为 EPYC 9124。每个任务独立快照、tmux 会话与全新输出目录。使用运行表中的提交和对应 launch.sh、config、packages、inputs.sha256 核对。不得在已有输出目录重新训练。工作树的 outputs/E4_67C25_response 下以运行表的 run 命名，Z 下 jobs/任务名/run 指向原目录，backup/任务名/files 为同机副本。大型数据和权重仅留服务器。

[命令表](commands.tsv) 中模块前缀为 `experiments.E4_67C25_response`，调用方式为 `python -B -m 前缀.模块 参数`。unittest 直接用标准库。ROOT 表示研究根，OUT 表示每次独占的新输出目录。C22/cs28a1 等代号对应历史任务 run 文件所指目录，c25 开头的代号同理。每次重跑需核验新回执和依赖哈希，不能把重跑结果冒充已封存的运行。原始依赖均在项目已有存档。

- 先导出受控输入 bank，再做 fit 的 c5 分支。CF 用 fit 的 cf 分支以及 repeat，三次均独立训练 early、late、geo。受控每折分别训练三种方案。所有权重取第 24 轮末轮，读出 FP64，禁 TF32，启用确定性算法。输入保持既有 HY 精度与采样。训练种子及损失见预案。早晚方案参数量在 CF 为 83,883，在 C5 为 150,091。CF 的单卡训练由项目调度器分别分配 GPU 1、1、0，每作业申请 6,144 MiB，PyTorch 峰值分配约 525 MiB，峰值保留 650 MiB。两次补种并行。
- 评分用 pairs 和 chosen。rays 复核已付费点数，stopping 分离续查掩码与二查回复，demo verify 逐请求载入权重并重放。跨阶段输入哈希在 receipt.json。受控用 CPU 训练和评分。三次整仓测试分别通过 1,882、1,884、1,885 项，最后一次包含 30 项本轮专项。均执行 `sha256sum --check --quiet docs/results.sha256`。
- 只跑专项使用 `python -B -m unittest discover -s tests -p 'test_c25*.py' -v`。整仓 `python -B -m unittest discover -s tests -v` 需要原 HY、NoPeWorld 离线依赖及隔离的测试输出，完整环境按 c25test3 的 launch.sh 核对。

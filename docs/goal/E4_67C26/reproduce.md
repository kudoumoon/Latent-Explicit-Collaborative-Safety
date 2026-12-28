# 运行 C26 与核对证据

[阶段报告](README.md) · [独立复核](audit.md) · [运行账本](runs.csv) · [命令](commands.tsv)

## 公开检查

在研究分支根目录执行 `python3 -B docs/goal/E4_67C26/verify.py`。标准库即可。它逐一核对公开清单、训练及评分回执、每份权重登记、分母、动作状态、配对替换、预算和逐项守恒。完整再训练还需要服务器上的私有输入与权重。图像、深度、HY 特征、原始模型、日志和系统配置不在 Git 中。

## 单个请求

在服务器 E4 v2 工作树，使用现有 HY 环境。Python 3.10.12、NumPy 1.26.4、SciPy 1.15.3、PyTorch 2.8.0。模型使用预先提取的 HY 历史，对新输入仍需按原规格构建张量。本入口用于 C5 回放。历史号 0 到 167，动作 0 到 2 为侧 0 的 0.4、0.6、0.8 米，3 到 5 为侧 1 同三档。`self` 最多自选首查一块，`center` 先买中心再决定是否续查。以下命令只读。

```bash
set -eu
export PYTHONPATH="$PWD:$PWD/src:$PWD/E4 v1" PYTHONDONTWRITEBYTECODE=1
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONHASHSEED=0 CUBLAS_WORKSPACE_CONFIG=:4096:8
I="$(cd ../workspace/incoming && pwd)"
Z="$I/e467c26_20261229"
D=docs/goal/E4_67C26
P=experiments.E4_67C26_update
S=$(cat "$Z/jobs/c26seg1/run")
A=$(cat "$I/e467c25_20261229/jobs/c25c1/run")
B=$(cat "$I/e467c25_20261229/jobs/c25bank1/run")
pin=$(awk -F, '$1=="c26seg1" {print $NF}' "$D/runs.csv")
demo=(python -B -m "$P.serve" one "$S" "$pin" "$B" "$A")
"${demo[@]}" 28 4 center
"${demo[@]}" 34 4 center
"${demo[@]}" 34 1 center
"${demo[@]}" 34 5 center
"${demo[@]}" 34 4 self
```

读取该历史所属的留族折权重，单次只向模型提供该方向到指定长度为止的前缀。初始拒绝保持不变。一次查一个 32×32 深度块。同一已付费块可核验该请求更短前缀，不跨请求免费共享。`p` 为先验风险分，`post` 为中心查空后分数，`updated_q` 为 C25 条件物证分数，`reads` 是实际购买记录。协议将严格穿透点提交给统一判决器。无点只沿用原判。回放服务进程会预载封存的应答库，实际访问以模拟请求为单位，未测在线设备传输。

## 完整记录与复现

1. [运行账本](runs.csv) 的 run 对应 `outputs/E4_67C26_update/<run>`。每项有独立快照、工作目录、时间、进程日志、设备、锁定输入与依赖记录。服务器 `$Z/backup/<task>/files` 按原字节另存，`$Z/backup/<task>/manifest.sha256` 可复核。备份与原件同机。每次重跑使用新目录，保留原始退出码。
2. 按 [命令表](commands.tsv) 的顺序与指定提交，在独立干净工作树执行 `python -B -m experiments.E4_67C26_update.<module> <arguments>`。`OUT` 为全新空目录，`ROOT` 为数据工作树根，`C25/c25bank1` 等按 `$I/e467c25_*/jobs/c25bank1/run` 内路径展开，无阶段前缀的任务号对应 C26。路径必须逐个作为一个参数传入。跨提交复算要用对应原始回执哈希。保留输入、命令、完整日志和退出码，父目录必须有退出码文件 `exit`。
3. A 在两张 RTX 5880 Ada 上分任务跑，种子 2401、2402、2403，单任务请求 6144 MiB，24 轮末轮，FP64。保留原始执行脚本和配置，单 GPU 按项目调度器分配。B、M、R、D、S 在 CPU 上复用资产，R 使用三线程，S 权重 24 轮末轮。训练回执核对 `training.json` 或 `fits.json`，公开 `*.train.json` 为相同文件。运行时长等字段会随重训改变，重训要另立血缘，不能用旧回执冒充新任务。
4. `c26a1`、`c26a2` 用错误的 range 参数列表，在第一批前失败。修正后以 `c26a1b`、`c26a2b` 独立执行。R 的原始 `c26raw1` 在写出权重、预测和 `seal.json` 后，因分母元组长度错误退出 1。`c26reval1` 只接收该失败类型，锁定原代码与两份数组，并确认唯一变更为补入既有 11 组。要重新拟合 R，可在修订版直接运行 raw，原运行和失败保留。
5. 测试任务执行 `python -B -m unittest discover -s tests -p 'test_c26*.py' -v`、`python -B -m unittest discover -s tests -v` 和 `sha256sum --check --quiet docs/results.sha256`。使用已有 E4 依赖、离线模型环境和隔离的临时输出。最终 42 项专项、1,927 项全仓及历史清单通过。专项已经包含在全仓中。

## 逐例表

- [requests.csv](requests.csv) 有两种入口各 1,008 条。空字段代表未购买或未触发，已买但查空有数值 0。初始与最终列是受控回放判决，truth 只用于评分。
- [interventions.csv](interventions.csv) 记录 96 对、两个方向的原始 logit。0 对应风险分 0.5。target 和 control 是同侧 0 至 8 的局部下标，scale 是各自原始隐藏差向量乘数。remove 指从危险换成正常来源，add 为反向。两者可包含同一个混合输入。
- [retention.csv](retention.csv) 为三个写入对照在 336 个 0.4 米请求取证后的三个长度判决。`removed_index` 是研究副本替换的槽位。不同长度共享同一已购观测的分析只衡量记忆价值。
- [continuation.csv](continuation.csv) 是 214 个获准二查请求。顺序、余额与花费分别按未来分支重置。cover 为乐观角覆盖的前缀列数，实际放行仍需深度验证。
- `export.py` 从只读备份重建这四张表。准备独立目录，按 `<task>/files/<file>` 放入经回执核验的 c26transfer1 的 paired.npz、c26demo1 的 replay.json、c26credit1 的 dispatch.npz 与 answers.npz、c26mem1 的 updates.json 和 c25chosen1 的 private.npz。执行 `python -B docs/goal/E4_67C26/export.py 输入目录 新建的空目录`。程序不会覆盖既有文件，需安装 NumPy。

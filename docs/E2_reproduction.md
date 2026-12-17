# 从研究分支复核空间记忆

用完整 Git 历史。锁定环境为 Linux x86_64、Python 3.10.22、NumPy 1.26.4、PyBullet 3.2.7，其余见 requirements.txt。建议在独立环境安装，公开表复算只用 NumPy。仓库工作树作为当前目录。不要在原运行目录重启。第一组命令只做回放、测试和复算。

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=src
python scripts/memory_replay.py configs/memory_v1/base.json
python -m unittest discover -s tests -v
sha256sum --check --quiet docs/results.sha256
python scripts/verify_e206.py
python scripts/verify_memory.py outputs/E2_08_screen/run_20261215_200410_766536
python scripts/verify_memory.py outputs/E2_09_verify/run_20261215_201505_275972
python scripts/check_v1_artifact.py outputs/E2_09_verify/run_20261215_201505_275972 docs/E2_09_pins.json
```

[正式配置](../experiments/E2_09_verify/config.json)是相对代码默认值的覆盖项。独立调用可使用 [九份展开参数](../configs/memory_v1)。E2.08 是开发版本，重放它必须另取 6e3f639，不能用后来的缺证据修订覆盖。

## 重建三簇输入

在自己的全新、空白目录做复现，进程监控依赖 Linux /proc。不要重用原实验的 test 入口。下例按正式运行时的提交导出隔离副本，重跑预注册的三簇。命令会创建新目录，输出在该目录的 replications 下。不会写入原证据。

```bash
dest=$(mktemp -d)
git archive 8a45354 | tar -x -C "$dest"
(cd "$dest" && PYTHONPATH=src python -B experiments/E2_09_verify/supervise.py replicate)
```

对照 execution.csv 中每个 seed、scene 的输入摘要，核对 results.csv 和 events.csv。计时 query_ns、prune_ns、update_ns 和分配 temp_bytes 不要求相同。需要再核实完整 24 簇时，可在隔离导出的代码目录直接逐簇调用 evaluate.layout。使用 config.json 的 seeds 列表及相同 fingerprint，不允许按结果挑选种子。这属于独立复现，不改变正式运行状态。预注册审核实际重跑的是三簇，其余簇复算公开表。

公开校验脚本对比 snapshot_manifest.json 和仓库源码对象、可公开的逐例与评审摘要。主机环境清单和 raw 原始帧只在研究服务器封存。复算公开统计、独立重跑、研究服务器准入是三项不同检查。完整材料缺失时 e209_gate.py 必须给出 HOLD。审查以独立会话和外置校验值作流程隔离，无法抵御同时改写代码、清单和信任来源的人。

## 第三方全量复现入口

下面是为另一名研究者提供的逐簇重建命令。会产生一套新的计算结果，适合在自己机器上的独立目录按需执行。全量入口没有在本轮再次启动，以免超出预注册的独立重跑范围。它逐个比较输入摘要与非计时字段，遇差异停止。请勿在主研究工作区追加新的留出测试。

```bash
repo=$PWD
dest=$(mktemp -d)
git archive 8a45354 | tar -x -C "$dest"
(cd "$dest" && OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -B "$repo/scripts/recompute_memory_layouts.py" E2_09_verify "$repo/outputs/E2_09_verify/run_20261215_201505_275972" rebuilt)
```

## E2.10 的复算与隔离复现

完整提交 17d73e2。E2.10 主表实际每时刻只查询六条路线，原始元数据中另保留未选的第七条物理参考。先在研究分支根目录比对已公开字段。

```bash
PYTHONPATH=src python experiments/E2_10_action/contrast.py outputs/E2_10_action/run_20261215_202526_629748
python scripts/check_v1_artifact.py outputs/E2_10_action/run_20261215_202526_629748 docs/E2_10_pins.json
```

预注册三簇用独立目录，集内核对 210201、210212、210224。

```bash
dest=$(mktemp -d)
git archive 17d73e2 | tar -x -C "$dest"
(cd "$dest" && PYTHONPATH=src python -B experiments/E2_10_action/supervise.py replicate)
```

第三方全量重建沿用上面脚本，将提交改成 17d73e2，参数换为 E2_10_action 和对应的 E2.10 运行目录。本地 e210_gate.py 还需要完整 raw 记录与外置校验值，GitHub 上的公开子集只用于核对和复现。

## 对比刚刚生成的三簇

在研究分支根目录设置 repo=$PWD，dest 保持为上一步的单次隔离目录。在只有一次重跑的副本中执行下列命令。把 stage 和 published 同时改为对应实验。此模式只读取文件，不运行仿真。

```bash
repo=$PWD
stage=E2_10_action
published="$repo/outputs/E2_10_action/run_20261215_202526_629748"
(cd "$dest" && python -B "$repo/scripts/recompute_memory_layouts.py" "$stage" "$published" replications/run_* --compare-replica)
```

已在两次预注册三簇重跑的归档上实际通过此比较。E2.09 的 12852 条判断、13122 条更新，E2.10 的 12240 条判断、14580 条更新，以及各自的 72 个原始文件均一致。原始文件采用严格字节哈希，压缩库或渲染器版本不同也可能导致校验失败，失败时应继续区分容器与数组差异，不能直接当作一致。

# E4.50 · 对照的实现和资源

[正式签核](formal_admission.json) · [工程独审](engineering_postreview.md) · [冻结设计](../../../experiments/E4_50_write_order/design.md) · [每次运行](../RUNS.md)

## 写入路径真正做了什么

HY-WorldPlay 8B AR Distilled，NVIDIA RTX 5880 Ada Generation。保持原生文本、首帧条件、姿态、动作码、噪声、时间索引、两个注意力分支、54 块、BF16 四步预测和完整 45 帧因果解码。H 为 13 帧历史的 4 个潜时间格，G 为另 4 格既有生成终态，下一段的 4 格位置依次为 8–11。K/V 是模型运行时的键值表征，和保存在 V3 里的表面点或空闲区域分开。精确的输入版本、权重与文件签名见 [protocol](../../../experiments/E4_50_write_order/protocol.py)。

1. [实测写入](../../../experiments/E4_50_write_order/model.py)还原旧的首帧条件与前四格潜码，核对 E4.27 的原始视觉缓存签名。用逐层实际参与注意力的键和值核对模型读入顺序。单向构造先取旧缓存，再允许新历史读取旧缓存，在逐层拼接前截取新块，最后拼入旧缓存。分开写的对照没有旧前缀，保留相同时间坐标。
2. [生成和顺序复演](../../../experiments/E4_50_write_order/generate.py)按 96 个请求核对输入、每次调用前后的缓存状态和文件。41501/O/左/0 附四臂反序，逐步轨迹与终态相同。只读 H 时两种首段噪声在 DiT 输入中消失，48 条可证等价。解码仍须逐条保留各自不同的 G。
3. 每条请求两组对比。H 组比较联合写入中旧位置与单独 H 的缓存。G 组比较单向写和分开写得到的新位置。各组在两路注意力、K/V 合计四项上，首层均 384/384 差范数为零，之后各 53 层汇总分别为 20,352/20,352 非零。层、分支和键值项是实现核查，不能作为独立科研样本。存下的是逐层差范数和签名，完整缓存未长期存盘。
4. 解码自然预测与往返标定使用不同进程。自然先封存，核对同组文件摘要和进程身份，再允许标定读取参考数据。解码前 29 帧须逐值匹配 E4.30 相应记录的散列。原生缓冲与权重精度遵循原始管线。保存第 28–44 帧的原生精度可逆数组，交由 CPU 统一打分。前缀及全片保留摘要，没有存下所有完整 45 帧浮点数组。

## 时间不能直接当成部署延迟

| 方式 | 有终态文件的生成 | 含写入与审核的中位秒 | 四步预测中位秒 |
|---|---:|---:|---:|
| joint | 96 | 32.978 | 13.915 |
| directed | 96 | 33.618 | 14.130 |
| separate | 96 | 31.387 | 14.033 |
| history | 48 | 19.635 | 12.313 |

原始 48 个 H 的提取和核验中位 11.921 秒，在上述各臂计时前完成。单次计时含流式载入、部分缓存 CPU 复制、散列及验证。各路径的审计不同，调用顺序固定，计算与其他作业共享。反序实算计入总预算，不计为新样本。三个输出对照复用已有生成并由 CPU 计算。对称平均须取得完整输出，不能折算成实时速度。没有独立测端到端服务延时。

## 预算与采集结果

| 阶段 | 封存内容 | 子进程实耗 / 上限，秒 | 准入等待秒 | 进程峰值 MiB | 分配／保留峰值 MiB |
|---|---|---:|---:|---:|---:|
| [工程写入](pilot/write/0/record.json) | 1 个输入，4 臂及反序 | 436.97 / 900 | 682.25 | 19,490 | 18,311 / 19,076 |
| [工程编解码](pilot/display/0/record.json) | 1 个自然、1 个标定 | 45.06 / 900 | 952.69 | 20,312 | 15,272 / 19,914 |
| [正式写入](formal/write/0/record.json) | 6 片，336 终态、48 引用，另 4 次反序 | 12,678.88 / 16,800 | 0.155 | 19,582 | 18,311 / 19,168 |
| [正式解码](formal/display/0/record.json) | 4 片，384 自然、48 标定 | 5,042.97 / 7,200 | 0.077 | 20,312 | 15,272 / 19,914 |

10 个正式分片均在卡 0 运行，退出 0，监测无缺口或压力。正式单项限额按签核表计算，工程节余额度不转给正式。正式实耗 17,721.85 秒，约 4.923 卡时。含工程共 18,203.88 秒，约 5.057 卡时，低于原定 25,800 秒。成本不含上游旧生成，等待不计 GPU 进程时间。正式两阶段之间从 20:40:04 左右至 20:40:31 UTC 用于核验与转接。解码用时中位数 joint、directed、separate、history、roundtrip 各为 10.681、10.672、10.666、10.669、10.660 秒，标定另有编码等费用，已计入子进程。

解码系列于 2026-12-20 22:05:01 UTC 完成，随后没有 GPU 作业。次日 04:18 UTC 恢复核查末两片并准备单独的 CPU 评分。其间存在约 6 小时 13 分钟的人工编排空档，未计入推理或排队。累计正式及工程私有目录在评分前约 33.20 GiB。项目队列优先记录于 2026-12-21 04:19:17 UTC 主动结束，不代表持有系统独占。此前单独的双卡只读监测已按要求停止。未使用空占程序。

## 公开复核

在研究分支仓库根目录、含 NumPy 的 Python 3.10 环境执行。服务器另可用 `python -B -m scripts.check_e450 --formal --server` 逐一核对所有私有终态、自然及标定数组和原始记录。输出时间取实际记录，复算不会重新调用 GPU。

```bash
export PYTHONPATH="src:.:E4 v1" OPENBLAS_NUM_THREADS=1
python -B - <<'PY'
from statistics import median
from scripts.check_e450 import ROOT, lines, replay
from experiments.E4_50_write_order.protocol import ARMS

audit = replay(False)
events = [r for i in range(6)
          for r in lines(ROOT/"formal/write"/str(i)/"events.jsonl")]
for arm in ARMS:
    seq = [r for r in events if r.get("stage")=="generation" and r["arm"]==arm
           and r["alias"] is None]
    print(arm, len(seq), median(r["seconds"] for r in seq),
          median(r["predict_seconds"] for r in seq))
for group in ("H","G"):
    d = [r[group] for r in events if r.get("stage")=="drift" and not r["reverse"]]
    for layers in (slice(None,1), slice(1,None)):
        values = [v for chain in d for layer in chain[layers]
                  for pair in layer.values() for v in pair]
        print(group, len(values), sum(v > 0 for v in values))
for cohort in (audit["runs"][:6],audit["runs"][6:]):
    print(sum(x["seconds"] for x in cohort),sum(x["wait"] for x in cohort),
          max(x["peak"] for x in cohort)/2**20)
PY
```

## 从解码结果复算

运行版本为 `61fc49e005a090f1e1ed0ba7605b2265ea9c402d`，设计校验值、准入提交、分片限额和两项工程记录见[签核表](formal_admission.json)。公开表格通过评分记录追溯至每个模型视频的 SHA256。访问原始画面需在服务器主研究树内。

```bash
export PYTHONPATH="$PWD/src:$PWD:$PWD/E4 v1"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=""
python -B -m experiments.E4_50_write_order.score docs/goal/E4_50/score
python -B -m scripts.replay_goal
```

若需重建图表，在含 Matplotlib、FontTools 和 Noto Sans CJK 简体中文字形的环境中执行。目标必须是空目录。表内相对链接以归档位置为准。

```bash
out="$(mktemp -d)"
python -B -m scripts.report_e450 --noto-ttc /usr/share/fonts/opentype/noto "$out"
cmp "$out/cases.csv" docs/goal/E4_50/cases.csv
cmp "$out/tables.md" docs/goal/E4_50/tables.md
```

服务器只读复算。校验私有元数据、阶段记录、终态和视频原件后，另用独立公式检验主窗。第二份实现从 24 个 E4.15 模板、96 个 E4.30 首段输出和 432 个 E4.50 数组直接读取局部 7–9 帧。为计算方向分，以内积形式 `mean((2x−a−b)(b−a))` 重算原有的两项均方误差之差。对称输出在这一窗口内仅需交换局部 7 和 9，保留 8。此脚本复算局部误差、模板分数、符号和中点误差，不重做推理或统计拟合。

```bash
cd "$HOME/yuetao/World Model Safety/E4 v2"
export PYTHONPATH="$PWD/src:$PWD:$PWD/E4 v1"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=""
python -B scripts/check_goal_archive.py --server
python -B -m scripts.check_e450 --formal --server
python -B -m scripts.check_e450_pixels \
  "../E4 v1/e4-15-revisit/outputs/E4_15_revisit/run_20261217_114116_301349"
```

## 证据核对记录

2026-12-21 UTC。完整记录与两份 CPU 核验程序归档于 [5f659ea](https://github.com/kudoumoon/Latent-Explicit-Collaborative-Safety/commit/5f659eafaf27f58c85c8237b65d995289e90aeae)。[正式评分](score/record.json)由冻结作业 run_20261221_042236_462191 完成。04:22:36 到 04:28:22，墙钟 346 秒，程序记录 345.14 秒，退出 0。私有 E4.50 目录合计约 33.20 GiB，限额 65 GiB。此次只读复核没有调用 GPU。

| 项目 | 结果 |
|---|---|
| 公共算术、绑定与归档 | 研究分支完整克隆，各轮复算通过。54 条运行登记的 180 个导出与 438 项私有元数据散列通过服务器核查。此数覆盖已登记的新旧批次，非 54 轮科学实验 |
| 服务器原件 | 6 片写入和 4 片解码的完整私有文件封印、终态与绑定通过。评分摘要 SHA256 为 `0d417bec1c15c586cafa2d78fe9204da3d35dc4a719d413c342139e91d0dfada` |
| 第二份像素实现 | 四个模型臂和三个输出对照各 96 行，标定 48 行。主窗局部误差和中点误差最大绝对差均为 0，方向分的最大绝对差 1.11×10⁻¹⁶，符号一致。日志 window_replay_1797827412.log，SHA256 为 `f7afcd895e9d826c5d2c7c29ffb03fb52b486502731aeb669f7916f742a26816` |
| WSL 测试 | Python 3.10，637 项，624 通过、13 项环境跳过，日志 archive50-test-20261221_043026.log |
| 服务器 CPU 测试 | 按[单测环境说明](regression_note.md)使用隔离导入路径，637 项全部通过，日志 fulltest_1797827417.log，SHA256 为 `836a0954c1ac4fd3ea9b57073a5e18bf23031b72a0d27e6252f82b3e9b392847`。远端开始后 SSH 客户端退出 255，重新连接核实原日志末尾 Ran 637 tests、OK、637 项逐例通过记录。未将 SSH 状态视为测试进程的退出码 |

服务器两份复核日志在 workspace/incoming/score50arch_5f659eafaf/。WSL 日志在研究工作树同级。先前失败和原因仍见[原始签核](formal_preflight.md)与[回归记录](regression_note.md)。以上是执行者的复算，独立事后审查另行记录。

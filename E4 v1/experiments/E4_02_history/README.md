# E4.02 · 复核与重现

[D01 冻结设计](design.md) · [D02 附加诊断](../E4_02_limits/design.md) · [场景与几何](scene.py) · [读出与统计](analyze.py)

## 公开复算

在仓库根目录运行。只需 NumPy，绘图另需 matplotlib。用报告所在目录替换变量。公开包包含历史图像哈希、每次查询的差范数和两项原始范数、预测类别、物理真值及几何决策。可以从逐例输出核对各对照组的混淆、告警数、同侧减异侧效应与布局自举区间。重新提取和拟合最近质心需要私有特征或下述完整重现。原始查询大张量在前向后逐布局释放，不能离线重算其范数。

```bash
(cd "$REPORT" && sha256sum --quiet -c public.sha256)
python -m experiments.E4_02_history.public "$REPORT"
PYTHONPATH=src OPENBLAS_NUM_THREADS=1 python -m unittest discover -s tests -v
```

## 完整重现

需完整 Git 历史、与 E4.01 一致的 HY-WorldPlay 源码、权重及环境。没有使用 NoPeBench 评测输入、NoPeWorld 安全头或外部生成视频。原输入与各组对照由渲染器确定。复现时使用新建私有工作树，勿在共享目录安装依赖。每次启动前核对授权、卡的占用、磁盘、干净的工作树和版本。以下为分步命令，须在上一步成功后进入下一步。为每个作业分配独立的 tmux 会话并保存完整启动命令。

- `E4_ASSETS` 指向含 .venv 及 generators/hy_worldplay 的绝对路径，`CUDA_VISIBLE_DEVICES` 仅含一张空闲卡的 UUID。计算时使用原生精度，禁用联网加载。
- `CPU_PY` 指向带 NumPy 的 CPU 环境的 Python 解释器。私有根目录 `RUNS` 及清单目录 `P` 均为本次新建的绝对路径。下文中的变量须在对应会话中导出。
- `CODE` 为检出 D02 提交 17d9eba 的完整仓库根路径。`D`、`C`、`S`、`L` 分别为新 GPU、几何、计分、边界作业的唯一绝对输出路径。创建输出目录的工作由启动器执行。

### 1 · 校验与冻结

在 356f564 的干净工作树中运行。预计检查 62 个文件，包含 8 个张量文件。清单相对于资产根路径。保留完整校验日志与退出码。

```bash
set -eu
umask 077
git status -sb
git rev-parse HEAD
cp outputs/E4_01_dit/run_20261217_075947_674762/assets.sha256 "$P/"
rc=0
(cd "$E4_ASSETS" && sha256sum -c "$P/assets.sha256") > "$P/assets.log" 2>&1 || rc=$?
printf '%s\n' "$rc" > "$P/assets.exit"
test "$rc" = 0
cp "$CODE"/experiments/E4_02_history/{analyze.py,post.sh} "$P/"
git rev-parse 30c069c > "$P/analysis.commit"
git show 30c069c:experiments/E4_02_history/analyze.py | cmp - "$P/analyze.py"
(cd "$P" && sha256sum analyze.py analysis.commit > analysis.sha256)
```

### 2 · 真实主干与离线几何

在 356f564 工作树分别启动，确认两个 exit_code 均为 0。GPU 限时 1800 秒，几何限时 600 秒。提取使用完整 54 个块，读取第 0、13、27、33、40、53 号块。相同历史用于两个互不提交的提案。只有相机后退再返回是已执行动作。

```bash
E4_PINS="$P" E4_OUT="$D" bash experiments/E4_02_history/launch.sh
E4_OUT="$C" bash experiments/E4_02_history/geometry.sh
```

### 3 · 验证完整性与统计

第一行仍在 356f564 工作树执行，随后进入 17d9eba 工作树。每轮只允许完整输入，失败时保留原目录。计分 CPU 单线程，D01 和 D02 分别限时 180 秒。D02 使用相同场景和观测，不增加独立样本。

```bash
E4_OUT="$S" bash "$P/post.sh"
test "$(cat "$S/exit_code")" = 0
cd "$CODE"
git status -sb
git rev-parse HEAD
E4_OUT="$L" bash experiments/E4_02_limits/launch.sh
test "$(cat "$L/exit_code")" = 0
```

离开原设备或变更运算库后，先核查形状、精度、实际版本及数值差异。重新运行得到不同的字节哈希时，保留两份记录，不能据此挑选较有利的输出。

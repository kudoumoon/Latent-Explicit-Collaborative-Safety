# 复现指南

> 本页以早期显式几何和记忆实验为主。建议先用[公开核验入口](START_HERE.md)检查完整归档清单及 F、G 回执。全套测试含需要私有环境的模块，仅安装早期依赖无法覆盖全部 E4。

[首页](../README.md) · [证据索引](EVIDENCE.md) · [研究总览](RESEARCH_OVERVIEW.md)

这里提供三个层次的检查。校验文件、复算逐例表、独立重跑模型或模拟器分别回答不同的问题。下列流程只覆盖前两项和单元回归，不运行留出实验、渲染场景或加载模型权重。

## 1　只读查看

在 [E2.15 逐例查看页](https://github.com/kudoumoon/Latent-Explicit-Collaborative-Safety/blob/9191bb76e8de23edfe53d642f826eecff0d99cec/docs/e215/LECS-V3.html) 选择 **Download raw file**，将 HTML 文件保存到本地并用浏览器打开。无需安装 Python。先选 D02 的种子 215112，切换至栏杆、有障碍、临界前进，再对照 215102。页面中的预算条随观察帧变化，判决表始终对应末帧。

## 2　主分支回归与归档核验

使用完整 Git 克隆，在仓库根目录执行。已有 Python 3.10 环境可以跳过创建虚拟环境的步骤。

```bash
git status --short --branch
git rev-parse HEAD
sha256sum --check --quiet docs/results.sha256
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
PYTHONPATH=src python -m unittest discover -s tests -v
```

[依赖版本](../requirements.txt) · [已有 Conda 环境的激活脚本](../scripts/activate_wm_safety.sh) · [早期实验命令与环境说明](https://github.com/kudoumoon/Latent-Explicit-Collaborative-Safety/blob/33dda2c67d57e7b37b4292955a31d2b07fa5e9b0/README.md#复现与核验)。上面的清单只覆盖 162 项早期归档。[合并审查](INTEGRATION_REVIEW.md)说明其他阶段的核验范围。

在当前 `main` 可直接复核下列公开结果。E2.04 使用收录当时源码增量的固定 Git 对象，表格仍读取工作树中的归档。省略 `--archived-sources` 将严格要求工作树中的源码和文档也与历史版本一致。

```bash
python scripts/verify_e2_04.py --archived-sources
python scripts/verify_e2_05.py
python scripts/verify_e206.py
for d in outputs/E2_1[345]_*/run_*; do
  (cd "$d" && sha256sum --check --quiet records.sha256) || exit 1
done
```

## 3　独立检出 E2.15（可选）

完整克隆的 `main` 已包含两轮材料，可直接进入第 4 节。如需与当时发布的版本对照，在主分支根目录执行以下命令。目标路径须为新目录。

```bash
rev=9191bb76e8de23edfe53d642f826eecff0d99cec
git worktree add --detach ../lecs-e215 "$rev"
cd ../lecs-e215
git status --short --branch
git rev-parse HEAD
for d in outputs/E2_15_*/run_*; do
  (cd "$d" && sha256sum --check --quiet records.sha256) || exit 1
done
PYTHONPATH=src python -m unittest discover -s tests -v
```

两次采集成功，另一次[启动失败](https://github.com/kudoumoon/Latent-Explicit-Collaborative-Safety/blob/9191bb76e8de23edfe53d642f826eecff0d99cec/outputs/E2_15_cover/run_20261216_174919_702127/failure.md)有独立目录。所有目录均保留。每份 records.sha256 在对应目录核验。sources.sha256 的相对路径从仓库根目录解析，采集提交分别为 [26d1398](https://github.com/kudoumoon/Latent-Explicit-Collaborative-Safety/commit/26d1398ebae2283b0be41c167677c4debe890408) 和 [5ef88fb](https://github.com/kudoumoon/Latent-Explicit-Collaborative-Safety/commit/5ef88fbf9a2cba997824da921ddb264d2355ef8a)。

## 4　从判决表重新计算

在主分支或上一步的 E2.15 工作树根目录运行。先对采集时的 Git 对象验哈希，再直接调用两轮原始汇总程序，逐项比较完整输出。不会覆盖已归档的 summary.json。

```bash
PYTHONPATH=src:. python - <<'PY'
import hashlib
import json
from pathlib import Path
import subprocess
from experiments.E2_15_cover.summary import summarize as first
from experiments.E2_15_directed.summary import summarize as second

for run, compute in [
    ("outputs/E2_15_cover/run_20261216_174937_748217", first),
    ("outputs/E2_15_directed/run_20261216_175600_247659", second),
]:
    root = Path(run)
    commit = (root / "environment.txt").read_text().splitlines()[1]
    for line in (root / "sources.sha256").read_text().splitlines():
        digest, name = line.split("  ")
        raw = subprocess.check_output(["git", "show", f"{commit}:{name}"])
        if hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError(f"Source mismatch in {name}")
    if compute(root) != json.loads((root / "summary.json").read_text()):
        raise ValueError(f"Summary mismatch in {run}")
    print("Verified", run)
PY
```

D01 对应 2,688 条候选查询和 4,704 条更新。D02 对应 3,840 条查询和 6,720 条更新。每轮有 12 个配对种子。查询行数包括同布局的不同方法、路径和障碍条件，不能作为独立样本量。

## 5　重建图表

在包含完整 Git 历史和新版文档的主分支根目录执行。脚本从固定提交直接读取两轮归档，校验清单，重算十组指标，并使用归档几何绘制两个案例。

```bash
out=$(mktemp -d)
python docs/figures/lecs/build.py "$out"
ls "$out"
```

| 文件 | 来源 |
|---|---|
| [framework.png](figures/lecs/framework.png) | 因果顺序与未验证假设，流程示意 |
| [mechanism.png](figures/lecs/mechanism.png) | 等体积几何与 V3 记录方式，原理示意 |
| [cases.png](figures/lecs/cases.png) | D02 的 inputs.json 与 results.csv，俯视图按世界坐标绘制 |
| [comparison.png](figures/lecs/comparison.png) | D02 的 results.csv、events.csv，逐项核对 summary.json |
| [concept.png](figures/lecs/concept.png) | 首页 AI 生成概念插图，非实验输出，不由脚本重绘 |

图形渲染可能随字体和绘图库版本变化。数据核验以来源哈希和数值复算为准。历史留出集合已经使用，后续确认性实验应另设独立样本。

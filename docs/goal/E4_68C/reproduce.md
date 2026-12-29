# E4.68-C 复现说明

[运行表](runs.csv) · [命令](commands.tsv) · [训练协议](protocol.md) · [补充试验](extension.md) · [追加复核](replication.md) · [公开清单](public.sha256)

## 公开复算

在研究分支根目录，使用 Python 3.10 或以上。

```bash
sha256sum --check --quiet docs/goal/E4_68C/public.sha256
python3 -B docs/goal/E4_68C/verify.py
```

复算脚本只依赖标准库，按原始回执核对公开文件和 CSV 换行，重建主要指标、分组、实际花费及冲突案例。gates.csv 是 C2b 三个已封存数组的逐行导出。拥有本地原始目录时，可用下列命令逐字节比较。

```bash
python -B docs/goal/E4_68C/export.py "$C68EVAL2" | cmp - docs/goal/E4_68C/gates.csv
```

## 已授权服务器上的离线单动作

从 E4 v2 研究树、原 HY 环境执行。只读已完成模型。历史从 0 编号，侧为 0 或 1，前缀 0、1、2 对应 0.4、0.6、0.8 米。下例使用原始 p 与 q 门。中心首查属于另一条策略。事后逐段触发在 policy.py 中独立回放。

```bash
export PYTHONPATH="$PWD:$PWD/src:$PWD/E4 v1" CUDA_VISIBLE_DEVICES=''
export NUMPY_MADVISE_HUGEPAGE=0 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=3
python -B - <<'PY'
import csv
from pathlib import Path
from experiments.E4_68C_future.probe import open_reader

root = Path.cwd()
def path(stage, job):
    f = root.parent/'workspace/incoming'/stage/'jobs'/job/'run'
    return Path(f.read_text().strip())

cache = path('e467c25_20261229', 'c25bank1')
seg = path('e467c26_20261229', 'c26seg1')
folder = path('e468c_20261229', 'c68fit11')
with open('docs/goal/E4_68C/runs.csv') as stream:
    pins = {r['task']: r['receipt'] for r in csv.DictReader(stream)}
svc = open_reader(folder, pins['c68fit11'], root/'outputs', cache, seg)
for center in (False, True):
    print(svc.read(34, 1, 1, center=center))
PY
```

## 重建训练与回放

1. 用 [A](../E4_68A/reproduce.md) 和 [B](../E4_68B/reproduce.md) 的摘要定位原始 a68capture3、C25 银行和初判、C26 物证、B split 及像素和几何权重。V11 使用原 C24 受控特征与 C2 旧槽标签。F3_ROOT 只对应 F3_joint_v1 的首个训练交接包。没有上传私有输入。
2. 每次使用运行表的精确提交与独立干净工作树。ROOT 指持有 outputs 的主树。输入别名 C25、C26、B 指前序阶段的对应运行，c68 开头的别名指本轮任务。每次新建空 OUT。运行表内的 SHA-256 为原件标识，不能改写旧回执配合新产物。新训练建立自己的哈希链。
3. 依据命令表调用 `python -B -m experiments.E4_68C_future.<module> <arguments>`，将路径别名逐个展开并正确引用含空格路径。按 prepare、train、measure、dispatch、retention、probe、policy 的依赖顺序运行。transfer 和 refine 另用 V11。f3 读取交接包，在原生环境执行交付脚本 check 和 verify。首次失败单列保留。test 行只代表回归检查。
4. Python 3.10.12、PyTorch 2.8.0、SciPy 1.15.3、NumPy 1.26.4。RTX 5880 Ada，两卡分别执行单卡任务。使用 FP64 训练读出，冻结原始 HY 缓存，CUBLAS_WORKSPACE_CONFIG 为 `:4096:8`，PYTHONHASHSEED 为 0。C5 每批 20 史，6 族轮流外推，8 方案 × 3 种子 × 6 折。V11 每批 4 史，6 个主方案加 3 个射线方案，各 3 种子。均用 24 轮末轮。训练曲线、实际划分与权重摘要见各任务的 train.json，V11 另存 [主配置](c68trans1.config.json) 与 [补充配置](c68refine1.config.json)。
5. 任务目录为 `outputs/E4_68C_future/<run>`。保留实际命令、版本、依赖、硬件、日志和权重。服务器的 `../workspace/incoming/e468c_20261229/jobs/<task>/run` 指向原件，`backup/<task>/files` 为同机副本，进入副本可运行 `sha256sum --quiet -c ../manifest.sha256`。同机副本不能防整盘故障。原始权重、私有数组与日志不在公开清单内。
6. c68test1 用项目历史资产绑定、隔离目录、只读依赖和 CPU 运行下列回归。32 项专项属于 2,037 项全量，均通过。旧结果清单核对通过。无 GPU 训练的环境也可执行第一节的回执复算。

```bash
python -B -m unittest discover -s tests -p 'test_e468c*.py' -v
python -B -m unittest discover -s tests -v
sha256sum --check --quiet docs/results.sha256
```

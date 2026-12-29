# 复现 E4.68-B

[报告](README.md) · [运行目录和来源摘要](runs.csv) · [精确参数](commands.tsv) · [预登记](protocol.md) · [追加检验](extension.md)

## 公开数据复算

在研究分支根目录运行。第一条命令使用 Python 标准库，检查文件、训练划分、概率、真实购买与最终判决、双向交换、分族与跨策略预算以及 V11 预警。第二条重算同折内分配上限相关的各策略计数。第三条为可选画图，使用本轮的 Matplotlib 3.7.2 与 NumPy。公开 CSV 统一 LF，校验时亦支持恢复原始 CRLF。图中每个点对应实际种子。

```bash
python3 -B docs/goal/E4_68B/verify.py
python3 -B docs/goal/E4_68B/within.py
python3 -B docs/goal/E4_68B/figure.py
```

## 单次动作与预查

服务器项目研究树根目录，使用原 HY 环境。下例不训练、不改历史。单请求只读取当前动作内的前缀，`center=True` 先花一次查询查中心。原位延长预测是另一类请求，`gap=True` 使用现有表面在同一原点的延长档覆盖。以下是验证集内已归档动作的离线接口，原始隐藏特征在 A 封存，绝对路径只在本地解析。

```bash
export PYTHONPATH="$PWD:$PWD/src:$PWD/E4 v1" CUDA_VISIBLE_DEVICES=''
export NUMPY_MADVISE_HUGEPAGE=0 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=3
python -B - <<'PY'
from pathlib import Path
import csv
from experiments.E4_68B_value.service import Service

root = Path.cwd()
incoming = root.parent/'workspace/incoming'

def path(stage, job):
    return Path((incoming/stage/'jobs'/job/'run').read_text().strip())

cache = path('e467c25_20261229', 'c25bank1')
seg = path('e467c26_20261229', 'c26seg1')
folder = path('e468b_20261229', 'b68fit11')
pins = {r['task']: r['receipt'] for r in csv.DictReader(open('docs/goal/E4_68B/runs.csv'))}
for arm in ('set', 'split'):
    svc = Service.from_run(folder, pins['b68fit11'], root/'outputs', cache, seg, arm=arm)
    for center in (False, True):
        print(svc.read(34, 1, 1, center=center))
    print(svc.future(34, 1, gap=True))
PY
```

编号 0–167 是历史，侧 0 或 1，前缀 0、1、2 分别是 0.4、0.6、0.8 米。服务加载六个留族检查点并选对应的外推权重。逐次查询有具体支付条目，只有严格证明能改成拒绝。无报警也保留提名。没有在线驱动用户或生成器。

## 训练、回放与证据链

- 先按 [A 复现说明](../E4_68A/reproduce.md) 取得封存的 a68capture3、原 A 权重、训练和输入摘要。C5 使用 C25/c25bank1、C26/c26seg1 和 C25/c25chosen1。V11 使用 C24/c24export1 与 C2 原始表，受控资产不上传。所有训练与验证均为已开发的切分。
- 每项运行从 [账本](runs.csv) 给出的 commit 新建独立干净工作树。服务器 `../workspace/incoming/e468b_20261229/jobs/<task>/run` 指向 `outputs/E4_68B_value/<run>`。保留 launch.sh、log、start、end、exit、commit、输入哈希、配置、环境与硬件。每次另建空目录 OUT。备份位于同机 `../workspace/incoming/e468b_20261229/backup/<task>/files`，进入该目录可执行 `sha256sum --quiet -c ../manifest.sha256`。同机副本不能防整盘损坏。
- 按 [命令表](commands.tsv) 对成功运行执行 `python -B -m experiments.E4_68B_value.<module> <arguments>`。将 ROOT 换成持有 outputs 的项目根目录，输入任务别名换成对应 run 的绝对路径，保留每个路径后的 done.json 摘要。训练按原登记先运行 learn、controls；评估分别使用 assess、bridge、candidate。missing 和 openwarn 是独立 V11 分支。首次 B6 中断有单独记录。CPU 只暴露空的 CUDA 设备，GPU 任务由已授权的调度器映射单卡。对重新训练的新输出另存哈希并建立新链，不能改旧回执以通过核对。
- 环境为 Python 3.10.12、PyTorch 2.8.0、SciPy 1.15.3、NumPy 1.26.4。隐藏缓存保留原始 BF16 位型，转成 FP64 用于下游学习。GPU 禁 TF32，CUBLAS_WORKSPACE_CONFIG 为 `:4096:8`。C5 的 180 折训练中每批 20 史，含末批，24 轮，三种子，不选最佳轮。PyTorch 峰值保留 2,072 MiB，申请 6,656 MiB，进程分配上限 6,144 MiB。B6 训练每批 4 史，24 轮，GPU 分配上限 4,800 MiB。B6 完整运行采用 `NUMPY_MADVISE_HUGEPAGE=0`，仅影响进程内存分配。没有改机器级参数。
- B6 和其他运行都以封存输出为准。回放程序按顺序读完盲测输入、封存购买计划、返回实测物证，再读取评估参考。训练阶段需加载训练标签与回复，按索引限制监督，文件级没有实现进程沙盒隔离。新数据应执行 [Hanqi 联调验收](../E4_67C20/HANQI.md)。
- 测试使用完整项目测试依赖和隔离临时路径。最终 b68test3 的 37 项专项、2,005 项仓库回归与历史摘要检查均通过。专项属于全量集合，不能相加。验证部署用 b68demo1 和 b68candidate1，每项各 2,016 个截断请求与 336 个方向的原位预测。

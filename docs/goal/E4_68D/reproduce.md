# E4.68-D 复现与原件索引

[阶段结论](README.md) · [17 个任务](runs.csv) · [参数及输入](commands.tsv) · [清单](public.sha256) · [前序资产](../E4_68C/reproduce.md)

## 只用公开文件复算

在研究分支的根目录使用 Python 3.10 或以上，无需 GPU 或外部依赖。

```bash
sha256sum --check --quiet docs/goal/E4_68D/public.sha256
python3 -B docs/goal/E4_68D/verify.py
python3 -B docs/goal/E4_68D/verify_decisions.py
```

第一个脚本检查哈希、代码与任务绑定、六折训练、配对交换、代理二查和动态回放。第二个脚本核对 C5 首查、分层残差、九分支成本、二查、写回和后继分歧。它还从静止间隙重算外移后折返的轴向间隙。公开 CSV 统一为 LF，原始回执可能使用 CRLF，核验脚本检查原始字节或还原 CRLF 后的哈希。清单不能替代对私有输入独立重跑。

单个例子可在根目录直接复查。前缀 0、1、2 分别对应 0.4、0.6、0.8 米。

```bash
cd docs/goal/E4_68D
grep '^relation6801,34,1,' d68eval1.actions.csv
grep '^relation6801,post,4,1,34,1,' d68eval1.paid_misses.csv
grep '^first_relation6801__gap,' d68memory1.memory_requests.csv | awk -F, '$4==34 && $5==1'
grep '^7,0,2,outward,' d68reverse1.branches.csv
```

## 持有原始资产时

- 记录从提交 a3bf56b8bd56b88cf52261760b4df6dcc62dfede 分出。每次执行在 [runs.csv](runs.csv) 给出的代码提交上用独立工作树，保留未改动的 HY 缓存、输入和资产绑定。读出使用 FP64、24 轮末轮，禁用 TF32。原环境 Python 3.10.12、PyTorch 2.8.0、NumPy 1.26.4、SciPy 1.15.3。设备为两张 RTX 5880 Ada，每个 GPU 任务只用一张。按作业起止时间，GPU 0 累计 466 秒，GPU 1 累计 499 秒，包含启动和测试。没有把这个时间当作核函数计时。C5 读出最大 reserved 为 2,837,446,656 字节，V11 为 1,849,688,064 字节。
- 原件为服务端主研究树的 `outputs/E4_68D_update/<run>`。运行记录在 `../workspace/incoming/e468d_20261229/jobs/<task>/run`。原命令、独立启动脚本、环境包、硬件、输入哈希、Git 信息、起止时间与退出码保存在各目录。核对原件和同机副本 `backup/<task>/files` 时均使用该任务的 `backup/<task>/manifest.sha256`。同机副本不防整盘损毁。权重、原始特征、全部正常动作的二查排名数组、私有数据及日志未上传。
- [commands.tsv](commands.tsv) 每一行对应 `python -B -m experiments.E4_68D_update.<module> <arguments>`，test 行另见下方。将 OUT 替换为新的空目录，ROOT 指原始持有 outputs 的 E4 v2 研究树。C21、C22、C25、C26 对应 E4.67 同名阶段，B、C 对应 E4.68 前序运行。斜线后的任务名以及无阶段前缀的 d68 任务名均指对应任务的原始 run 目录。展开后对含空格路径分别加引号。命令中的哈希校验原始回执。使用新训练产物时必须记录新回执和依赖，不能覆盖原件或绕开检查。
- 先运行 train 和 interaction，使用六族各留一族、每批 20 史、6801 到 6803 三个种子。10 个方案 × 3 × 6 共 180 个模型，保留所有轮次的联合损失和末轮权重摘要。exchange、memory 和 assess 依据已封存模型及命令表的哈希运行。物理标签、已付观测和原始预警分开。封存全地址反事实数组不代表实际购买了全部观测，评价时只计对应策略可见的实付回复。
- requery 依赖冻结 C 的 c68trans1 以及 V11 训练和开发资产，3 个训练方案 × 3 种子，每批 4 史。见[配置](d68query1.config.json)和[预评分封存](d68query1.seal.json)。dynamic 依赖 C22、C21 原始回放。reversal 只读取 d68live1 日志与 C22 几何，在查看动态结果后追加。反事实分支隔离计算，任何一条分支的复看结果都不传给其他分支。它们复用同一批候选，统计时不能视为独立样本。
- 两次 test 任务均使用历史资产绑定，禁用 CUDA。初次 22 项专项、2,059 项全量通过。补充反例后 24 项专项、2,061 项全量通过，专项已含于全量。两次均核对旧结果清单。原始启动脚本包含旧资产路径绑定，本页只列出与当前阶段相关的命令。

```bash
export PYTHONPATH="$PWD:$PWD/src:$PWD/E4 v1"
export NUMPY_MADVISE_HUGEPAGE=0 PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
export CUBLAS_WORKSPACE_CONFIG=:4096:8
python -B -m unittest discover -s tests -p 'test_e468d*.py' -v
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -B -m unittest discover -s tests -v
sha256sum --check --quiet docs/results.sha256
```

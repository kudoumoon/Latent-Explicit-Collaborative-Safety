# 复现 E4.68-A

[研究报告](README.md) · [评审与边界](audit.md) · [命令](commands.tsv) · [运行账本](runs.csv)

## 公开验证

在研究分支根目录运行 `python3 -B docs/goal/E4_68A/verify.py`。使用 Python 标准库核对公开文件与回执、折分、训练曲线长度、危险首址、成对排序、单请求支付与最终判断、先验干预方向。原始 CSV 的记录分隔符是 CRLF，公开版统一成 LF，校验原哈希前按原格式还原。没有把私有输入、模型文件或深度数组放进 Git。仅用公开材料无法重新提取 HY 或复算完整物理几何。

## 单个用户动作的离线回放

在服务器项目工作树根目录使用既有 HY Python 环境。历史号 0 到 167，侧别 0 或 1，前缀编号 0、1、2 分别代表 0.4、0.6、0.8 米。`self` 自选首查，`center` 先付费查中心块。

```bash
set -eu
export PYTHONPATH="$PWD:$PWD/src:$PWD/E4 v1" PYTHONDONTWRITEBYTECODE=1
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
I="$(cd ../workspace/incoming && pwd)"
Z="$I/e468_20261229"
D=docs/goal/E4_68A
capture=$(cat "$Z/jobs/a68capture3/run")
trained=$(cat "$Z/jobs/a68fit11/run")
cache=$(cat "$I/e467c25_20261229/jobs/c25bank1/run")
seg=$(cat "$I/e467c26_20261229/jobs/c26seg1/run")
receipt() { awk -F, -v task="$1" '$1==task {print $NF}' "$D/runs.csv"; }
demo=(python -B -m experiments.E4_68A_relation.service one
      "$trained" "$(receipt a68fit11)" "$capture" "$(receipt a68capture3)" "$cache" "$seg")
"${demo[@]}" 34 1 1 self
"${demo[@]}" 34 1 1 center
"${demo[@]}" 34 1 2 center
"${demo[@]}" 28 1 1 self
```

入口预载的是验证过的缓存、六折权重和计费回复库。单个请求只使用所在折的外推权重和该侧的请求内前缀。每个读块均保留相同像素对应的短档回复，不同请求间不共享免费答案。`prior` 为先验，`post` 为中心查空后的重新评价，`reads` 为实际扣费的块。q 是在危险样本上监督的条件物证分数，风险和 q 只控制复核。最终判断保留 V3 初判，只有付费取得严格穿透物证才能追加拒绝。脚本不执行 Movement，不写回冻结历史。

## 训练与评分

1. [运行账本](runs.csv) 按 UTC 登记每个独立目录 `outputs/E4_68A_relation/<run>`。每次保留分支、提交、干净快照、设备、依赖、原始日志和退出码。服务器 `$Z/backup/<task>/files` 是原文件的同机备份，可在其中执行 `sha256sum --quiet --check ../manifest.sha256`。未取得退出码的作业不可当作成功。
2. 使用账本指定提交的独立工作树，按 [命令表](commands.tsv) 对成功任务执行 `python -B -m experiments.E4_68A_relation.<module> <arguments>`。测试用 `python -B -m unittest discover -s tests -v`，需要项目回归环境。OUT 为本次新建的空目录，ROOT 为保有原始数据的工作树根，阶段前缀指对应阶段的历史输出。C25 与 C26 的路径展开方式同上。其他任务号对应 `$Z/jobs/<task>/run` 文件内的一整行。所有含空格路径按单个参数传入。E452_PACK 指 `$I/e452_admission_20261221/prepare1/pack`。完整环境、绝对路径和资源授权只保留在各运行的 launch.sh 与 config。失败项保留，跳过其重放。
3. 环境为 Python 3.10.12、NumPy 1.26.4、SciPy 1.15.3、PyTorch 2.8.0、RTX 5880 Ada。核对 [HY 权重](../E4_66C/weights.sha256)、[输入](../../../experiments/E4_68A_relation/capture.py)和原始版本。使用旧 C5 同一 BF16 配置，设备 1 准入 30000 MiB，进程限额 28672 MiB，种子 453，168 个 13 帧历史。前五帧也按旧流程编码，仅参与采集流程对齐。已结算的训练采用每进程 6656 MiB 准入、6144 MiB 分配上限和 FP64。保持训练种子与终轮不变。输入与执行设备的关系见对应任务脚本。
4. 原始缓存由 a68capture3 产生。a68fit、a68pair、a68sensor 分别对应 [主体](design.md)、[差分训练](paired.md)和[观测对照](sensors.md)。训练回执 `<task>.receipt.json` 指向 `<task>.train.json` 的原始哈希，后者含逐折权重哈希、外推历史号、峰值和逐轮损失。每折权重从磁盘重载后导出逐段原始分数与假设回复。a68score1/2/3 各自复核、回滚并评分，三个面板复用同一批历史。a68demo1 和 a68swap1 用 both 的 6801 折外权重。
5. 从母运行重算时逐层记录新回执，在后续参数中使用新哈希。基线依赖固定，若基线重新生成需另行比对输入与输出。运行脚本和源代码哈希以各提交为准，不能用最终工作树替代原快照做逐字节归因。

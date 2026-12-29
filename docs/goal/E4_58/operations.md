# E4.58　复核与归档

[任务及散列](runs.csv) · [矩阵收据](gram.json) · [拟合收据](data/done.json) · [优化状态](data/fits.json) · [输入约定](preflight.md)

## 逐例复算

在仓库根目录使用 Python 和 NumPy。WSL 复核使用 NumPy 1.26.4。统计复算独立于训练模块，读取本轮预测以及 E4.55、E4.57 的存档参照。先核对 54 条拟合状态、布局折、标签、三段累计风险和 P 整路交换，再以布局为单位重采样。

```bash
set -eo pipefail
(cd docs/goal/E4_58/data && sha256sum --check --quiet SHA256SUMS)
python3 -B docs/goal/E4_58/recount.py | diff -u docs/goal/E4_58/data/summary.json -
```

预测表中 B 表示 B33，BP 为 B+P，avg 为两路均值，wrong 为另一条路线，old 为旧 B+C，npw 为历史 Prediction。带有 _logit 的列为分段条件风险的对数几率，无后缀的风险为到该终点的累计值。npw 沿用历史接口直接转换。统计表中 paired 的键按对照减候选命名。fixed 和 harmed 分别表示改对和改错。近零的方向差可能因浮点舍入改变符号，两路平均按构造相同，不解释其正差计数。

## 服务器复核

执行记录位于 E4 v2/outputs/E4_58_reader，原始启动命令、依赖、设备、起止时间、版本、退出码和日志随任务封存。两次退出码均为 0。副本在同机 backups/E4_58_20261223，按任务逐文件校验，未提供异机整盘容灾。运行指针在 workspace/incoming/e458_20261223/jobs。下面命令只复核备份，不训练。

```bash
set -e
backup=../backups/E4_58_20261223
for run in "$backup"/s58*/run_*; do
    (cd "$run" && sha256sum --check --quiet ../manifest)
done
python3 -B docs/goal/E4_58/check_coefficients.py "$backup"/s58gram/run_* "$backup"/s58fit/run_*
```

1. s58gram 使用提交 8f939c9 和 E4.57 的 s57prep、s57warp、s57uniform。校验原始存档清单及全部 432 份特征。RTX 5880 Ada 卡 0，FP64，矩阵与 CPU 抽查最大归一误差 5.71 × 10⁻¹⁵。分配峰值 572653568 字节，缓存峰值 585105408 字节。没有重新执行 DiT 前向。
2. s58fit 使用提交 8e68769 和锁定的矩阵收据，在 CPU 完成六折九头。只做一次正式拟合。以矩阵与系数重建 72 组折外 logit，最大绝对偏差 8.53 × 10⁻¹⁴。三个新增测试、709 项全量回归及 docs/results.sha256 检查通过。
3. 原始矩阵、系数、环境及模型留在服务器。全量复现需使用经授权的 E4.57 归档与对应环境。入口为 experiments/E4_58_reader/execute.sh，先运行 gram，再以矩阵目录作为 fit 参数。启动器绑定原环境与收据哈希，独立重建的文件若散列不同应先核对数值与来源，不覆盖原运行。公开逐例复算不需要 GPU。

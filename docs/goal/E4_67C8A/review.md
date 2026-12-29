# E4.67-C8-A　独立复核与归档

**有条件通过，限 V11 既有开发集上的冻结读出诊断。** 结果支持分开检查历史响应、同历史排序与报警。没有独立物体归因、架构优劣、生成器依赖或显隐协同安全收益结论。

## 预审和独立数值审查

- pre_c8a 在运行前检查了[分工](../M2_EVIDENCE_ROLES/README.md)、C4-A 和 C6 的实现。要求双向重建标签角色、同报两侧绝对变化、D、排序、翻转和组内重复。几何对照含命令，不能等同完整 V3。冻结 Prediction 的原始安全 logit 在 C6 采集时已变号。
- post_c8a 在退出码为 0 后，独立核对 A、C2、C4-A 和 C6 的登记及哈希，从几何标签重建 56 对组合、3 个合格四格和 2 个关联组。未调用本次打分程序。15 行的 60 个原始 logit、物证标记、Δa、Δb、绝对变化、D、排序、报警和翻转均相符。概率计算最大绝对差 5.55 × 10⁻¹⁷。
- 审稿人指出 Q1 虽然排序正确，绕开侧升幅却更大。Q2 的绕开侧两次都误警，Q3 的绕开侧靠近阈值。Q2 与 Q3 共用历史。3 个受阻格报警、4/9 自由格误警是诊断计数，不能当成实际执行结果。Prediction 在 Q1 的 D 为正，两侧分数均下降。现有材料不足以证明单个障碍的因果作用。

## 工程复核

服务器 E4 v2，提交 `6c8960d1a42b0cbc7163e7b1ef00db616fea8012`。仅运行 [s67c8ascore1](runs.csv)，UTC 2026-12-25 14:06:48 至 14:06:49，退出 0，无重试。单线程 CPU，未调用模型或 GPU。无拟合或随机抽样。6 项专项测试与全套 929 项测试通过，历史校验清单通过。保留私有方向索引、运行命令、输入版本、环境、CPU 信息、日志与清单。公开匿名逐格分数及其摘要哈希。

在服务器仓库根目录用原环境核对原件。下列命令只读，不重新推理。

```bash
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
run=outputs/E4_67C8A_quartets/run_20261225_140648_363290
(cd "$run" && sha256sum --check --quiet manifest.sha256)
sha256sum --check --quiet "$run/inputs.sha256"
cmp "$run/summary.json" docs/goal/E4_67C8A/summary.json
python -B docs/goal/M2_EVIDENCE_ROLES/verify.py
python -B docs/goal/E4_67C8A/recount.py
```

若另行复跑，在原提交的干净副本、已验证输入和全新输出目录上运行 `python -B experiments/E4_67C8A_quartets/run.py "$NEW_OUT"`。保留原归档，不将旧命令中的输出目录用于重复运行。

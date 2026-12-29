# E4.39　同族已知位姿确认未达门槛

[冻结协议](../../../experiments/E4_39_confirmation/design.md) · [命令和环境](data/record.json) · [封存](data/seal.json) · [输入](data/inputs.jsonl) · [逐例](data/scores.jsonl) · [统计](data/summary.json) · [校验](data/public.sha256)

**问题**　不再使用 E4.35 的 12 个开发布局。确认 43501–43560 的 60 个新布局，原算法和判据由 7835727 锁定。预审 preflight39 通过，单次标记已写入。启动 af014bb，服务器 CPU 运行 510 s，峰值 RSS 225,880 KiB，未用 GPU。所有 6,120 个样本完成，技术退出 0。科学门槛失败，[独立结果审查](review.md) PASS-NEGATIVE。

**真实结果**　5,700 个静态正墙例，5,698 例获得估计。其中 4 个超出 15 mm，来自 43543 的双向自由边界（4320 和 4370，约 15.254 mm）和 43549 的偏航横移（4937 和 4987，约 17.393 mm）。最大偏航误差 0.43143°。超限事件为 2/60 布局，同族独立抽样假设下单侧 95% 精确上界 10.12%，不解释为单帧风险。原命令四组各 60/60 完整采样自由。区间判决 5,340 自由、238 穿透、120 接触未决，43518 另 2 个穿透未决。没有错误的确定判决，但零已接收超限是独立门槛。点估计对接触仅 54/120 判对，42 例误作自由，24 例误作穿透。

**去向**　关闭本次米制误差保证和依赖它的 [E4.40 D01](../../../experiments/E4_40_codec_pose/design.md)。不重开、不扩大误差带、也不把原命令子集的成功移作全量结论。原始候选留在服务器对应运行的 data/predictions.jsonl。只读复算用 `PYTHONPATH=src python -B -m experiments.E4_39_confirmation.score docs/goal/E4_39/data/scores.jsonl`。

# E4.01 · 首轮写盘失败

运行提交 `9ee5650`，退出码 1。k0 无钩子与只读前向完成，[预测摘要相同](events.jsonl)。第一次序列化时 safetensors 拒绝非连续的 query_0。没有完整张量文件，未执行 k1，不能用这一轮评价历史效应。原始日志留存于服务器。

[修正](https://github.com/kudoumoon/Latent-Explicit-Collaborative-Safety/commit/3910e12811be4c29217d143a3b0967c4e9c990f2)将副本整理为连续内存，逐项核对逻辑字节摘要相同后再写盘。样本、种子、推理精度与层位不变。[第二轮](../run_20261217_075947_674762/report.md)使用新目录。

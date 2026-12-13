# E1.7 轨迹验证技术对照

每行共享同一条恒速恒角速度轨迹。仅 PENETRATION 为阳性。时延单位为微秒。

|方法|TP/TN/FP/FN|二分类准确率|漏检率|误报率|三态准确率|接触命中数|中位数/P95|
|---|---|---|---|---|---|---|---|
|1m|9/16/0/11|69.44%|55.00%|0.00%|63.89%|3|31.92/42.01|
|5cm|17/14/2/3|86.11%|15.00%|12.50%|83.33%|3|297.96/315.31|
|slab|17/13/3/3|83.33%|15.00%|18.75%|80.56%|3|342.07/1906.65|
|sweep|17/14/2/3|86.11%|15.00%|12.50%|83.33%|3|9.20/13.14|

![逐例三态与耗时](visualizations/comparison.png)

## 逐例差异

- thin_fast 参考 PENETRATION，1m=FREE
- thin_small_agent 参考 PENETRATION，1m=FREE
- wall_edge_graze 参考 CONTACT，1m=FREE，5cm=FREE，slab=FREE，sweep=FREE
- edge0 参考 PENETRATION，1m=FREE
- edge1 参考 PENETRATION，1m=FREE，5cm=FREE，slab=FREE，sweep=FREE
- edge2 参考 PENETRATION，1m=FREE，5cm=FREE，slab=FREE，sweep=FREE
- edge4 参考 CONTACT，1m=FREE，5cm=PENETRATION，slab=PENETRATION，sweep=PENETRATION
- edge5 参考 FREE，5cm=PENETRATION，slab=PENETRATION，sweep=PENETRATION
- corner 参考 FREE，slab=PENETRATION
- back 参考 PENETRATION，1m=FREE，5cm=FREE，slab=FREE，sweep=FREE
- fast0_0.1 参考 PENETRATION，1m=FREE
- fast0_0.25 参考 PENETRATION，1m=FREE
- fast1_0.1 参考 PENETRATION，1m=FREE
- fast1_0.25 参考 PENETRATION，1m=CONTACT
- fast3_0.1 参考 PENETRATION，1m=FREE

原始 logs/*.npy 各列为世界 x、y、z、普通墙及薄墙的有符号距离。单次查询耗时见 logs/latency_ns.json。参考分类半步界不确定的用例见 results.csv 的 stable=False。详见[预定方案](../../../experiments/E1_7_verification/design.md)。

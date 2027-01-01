# M80 汇总失败与重放

[首次运行回执](results/m68heldlaw1.run.json) 对应 eeed0da。742 项阶段测试通过，原请求与扩展 F3 重放通过，全部 162 史已读取。评分复用了只取前 39 史的 event_relink.alarm_counts。迁移面板传入 89×34 的触发矩阵，类别掩码被截成 39×34，在 evaluate 的 counts(True) 处报 ValueError。作业退出 1，尚未写 transfer.npz 和 done.json。旧日志、代码和测试回执单独保留。

新任务 m68heldlaw2 只修正计数，明确检查所有类别形状相同、接触无重叠。补充 34、39、89 史首尾计数，错误形状必须失败。保持相同模型、地址规则、干预、评分范围及零 logit，不重训。旧函数仅在原有范围使用。

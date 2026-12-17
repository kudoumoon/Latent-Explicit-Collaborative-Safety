# D05 首版预算核验失败

93a6d43 的 combined 拷贝了 m 中的主表面数组，下一帧前两份都存活。metrics.json 中 peak 只统计 combined。补算每帧 payload 加 28 × (surface − spare)，8244/11520 次策略更新超出 20544 字节，最大 21552 字节。不得作为同预算证据。保留逐帧记录，修正为共享数组后另跑。

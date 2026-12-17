# 相机看到的东西，哪些值得先存？

**先给小球和大球一个公平的机会。** 写入和保留需要分开测，代码完全可以共用一个空间判断。只有在同样的持久容量下，分开控制确实保住了后来需要的证据，才有理由增加复杂度。

## 从论文和实现里借哪些思路

|一手材料与位置|可以借鉴什么|不能据此推出什么|
|---|---|---|
|[OctoMap 源码，computeUpdate](https://octomap.github.io/octomap/doc/OccupancyOcTreeBase_8hxx_source.html) |射线截短时可更新前方的空闲段，不能在截断点造墙。分别统计表面和空闲写入|离散空闲点覆盖不等于连续空间安全|
|[Funk 等，多分辨率地图，图 5](https://arxiv.org/pdf/2010.07929) |开阔空域可粗存，靠近表面时要细。优先检查薄边和门框|本轮没有验证变分辨率|
|[Voxblox，投影距离加权](https://arxiv.org/pdf/1611.03631) |观测可靠性可参与融合。深度噪声下再比较质量权重和硬阈值|不能把仿真远点一律判脏|
|[EWOK，三维环形缓冲](https://arxiv.org/pdf/1703.01416) |局部地图随相机移动。范围外丢弃可以构成简单基线|环形存储不决定写入该用哪个半径|
|[Look Before You Sweep，问题定义](https://arxiv.org/pdf/1901.06109) 和 [RAPPIDS，自由空间金字塔](https://arxiv.org/pdf/2003.01245)|对照整个动作扫过的区域检查可见性和通行证据|未检测到墙不代表能走|
|[Attention and Anticipation，预测可见性](https://arxiv.org/pdf/1610.03344)|当前运动可帮助预估后续哪些点值得处理。单列方向猜错的成本|预测方向不能提供新观测|
|[Video World Models with Long-term Spatial Memory，NeurIPS 2025 摘要](https://proceedings.neurips.cc/paper_files/paper/2025/hash/467655d26fcc207bca08915dc91964c6-Abstract-Conference.html) 和 [SMI v1](https://arxiv.org/html/2610.02521v1)|对比显式记忆和动作检索。固定检索器来测写入|画面一致性不能替代危险漏放和误停|
|[Keepsake v1 §3.4、附录 B.2](https://arxiv.org/html/2610.06588v1) 与 [ReWorld v1 图 4](https://arxiv.org/html/2608.23565v1)|前者让新旧记录一起竞争，后者分开准入、淘汰、检索。两套策略都有先例，主机外存也要算|生成质量排名不能决定本项目的安全策略|
|[ROG-Map 的局部地图实现](https://github.com/hku-mars/ROG-Map/blob/main/rog_map/src/rog_map/prob_map.cpp) 与 [NoPeWorld v1 外部深度对照](https://arxiv.org/html/2611.27963v1)|共用边界可行。最强替代方案还包括发现不确定就停的外部判断，必须一起报告能走多少次|不能仅凭增加一个外部验证器主张创新|

这是定向阅读记录。预印本以链接版本为准，在线源码未锁定版本，未运行外部项目。新假设是先允许尽量完整的有效观测参与有限容量的竞争，再让动作方向决定优先保留什么。要用方向变化、重新观察和容量压力尝试推翻它。

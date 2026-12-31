# E4.68-M　开发阶段保留的核心机制

适用范围为已有传感历史上的离线报警和物证提名。使用 [M23](M23.md) 局部选择的 HY、纯几何、错位重训三条完整路线作为共同开发参照。[M18](M18.md) 作为逐点版本，单独衡量冲突处理的代价。V3、C17 和 I 的独立空间保护维持原版。这里的选择不授权主实验、独测或线上执行。

## 本轮给出的选择

1. 将“可检索、被读出、影响报警、改变物理决策”分别核验。M23 HY 继续作开发参照。原请求识别 36/37 个危险，但误报 5/12 个合法接触。强几何识别 35/37，接触误报 4/12。不给任何一路独立执行权限。
2. 保留跨时间对应学习和独立报警、独立提名。M35b 的 仅优化后果的分支中，1,100 个中心位置变差而净空误差变小。继续把物理来源位置作为约束。单个位移读出和仅优化净空的方案不接管。
3. 保留来源、作用区间、覆盖和物理回复分开记录的接口。[M36](M36.md) 表明即使补全历史时钟，现有提名仍缺少可撤销依据的有效测量。现阶段不采用任一冲突自动全局撤警、同步掩码撤警或未经证实的写入淘汰变更。
4. 后续需要的是有独立复核机会的开发事件。预先按运动部件、时间和覆盖条件定义可评估样本，包含原危险仍在、确已移开、遮挡未能看清和另一危险仍成立的对照。对同一来源变换合法与危险动作，优先比较同等实际预算下是否正确保持、撤销、补回报警及保障正常接触。将不可测和没有机会的事件保留在整体分母，单列机会子集。数据、预算、独测和主实验的审批边界不变。

## 读一条用户指令

| 环节 | 可以读什么 | 交给下游什么 | 权限边界 |
|---|---|---|---|
| 历史对应 | 当前深度中心、过去深度、原相机内参、已观察片段的三层 HY | 每个中心在历史多个时刻的对应分布、位置和有效掩码 | 加权位置可能跨表面。不能作为真实物体身份 |
| 候选动作 | 上一步位置、用户原方向和位移、身体扫掠体与相同时钟 | 每个位置支持的候选动作和区间、固定风险、活动来源支持及共享面 | 一份历史解释在多个动作间复用。每个动作的时空相交必须分别算 |
| 两个读取接口 | 位置支持、来源置信度与固定风险 | 动作级警报和可单独查询的位置提名 | 低风险仍允许提名。找不到直接物证不能推出通行 |
| 局部复核 | 提名位置、对应历史观测与当前可用物理记录 | 该来源在相应区间的支持、冲突、不可见或未核验状态 | 同一时段有正反两种反馈时保留分歧。一个局部冲突没有撤销其他来源的权限 |
| 统一决策 | 已验证的身体及新增空间、到达时刻有效的表面与空闲覆盖 | 仍需单独验证执行前的可行运动、接触停止及未决 | 隐式侧无独立执行权。当前离线统计没有验证真实停止、画面或放行 |

**训练对象。** 由历史观测估计一个材料点在不同时刻的位置分布。物理层把同一组历史位置通过反向外推映射至运动时钟，与不同候选做同步扫掠。这一外推假设在转速改变或物体反向时可能失效。模型学到的当前位置相似和历史运动，并不自动等同于物理同一性。

**哪些信息必须区分。** 模型依赖某个位置、该位置属于目标物、该部位在到达时刻造成穿透、获得该回复实际改变正确决策是四个不同命题。[M32](M32.md) 检验目标与背景，[M34](M34.md) 只改 HY 贡献，[M35](M35.md) 同时核验材料位置和动作后果。[M29](M29.md) 是历史复核，未计入实时取得新观测的延迟。

## 可追溯回放

[对照统计](results/m68pipeline1.json) · [M23 原始回执](results/m68pipeline1.run.json) · [M35 拟合](results/m68alignedfit1.run.json) · [M35 评分](results/m68alignedscore1.run.json) · [补充评分](results/m68matcheck2.run.json)

公开核验在仓库根目录执行 `python3 -B docs/goal/E4_68M/check_reference.py`。仅用 Python 标准库校验公开摘要、依赖关系、原请求与扩展候选的计数闭合。原始样本、权重、逐例私有数组及完整命令在许可环境内，公开核验不重复模型推理。

许可环境按各回执的 commit、分支和 run 对齐独立工作树。Python 3.10.12、NumPy 1.26.4、SciPy 1.15.3、PyTorch 2.8.0、RTX 5880 Ada。每个任务使用独立新目录。核对原记录中 packages、config、launch.sh、inputs.sha256、dependencies、protocol.md 和训练权重摘要。逐行核实验收前的折外预测，不跨折复用参数。GPU 浮点运算受设备和库影响，poolcheck2 的 taps1 通过原始清单校验后改读同机备份。原始文件哈希用于识别输入与既存结果，重跑应另记摘要和数值差。

| 回执 | Python 模块，均位于 experiments.E4_68M_relations | 依次传入的参数，首个参数均为新输出目录 |
|---|---|---|
| m68alignedfit1 | aligned_consequence | expand1/data、transfer1、density1、site1、clock2、F 的 f68cap2、cap1、cap2、cap9、cap10 |
| m68alignedscore1 | aligned_score | alignedfit1、expand1/data、transfer1、density1、site1、fullowner1、pipeline1、relfit2、conswap1、conseqscore1 |
| m68matcheck2 | material_check | alignedfit1、alignedscore1、expand1/data、clock2、site1、fullowner1、conswap1、F3_13_joint_v2 根目录 |
| m68poolcheck2 | pooling_audit | conseqfit1、conseqscore1、expand1/data、site1、taps1 |
| m68scoped1 | scoped_feedback | askplan1、askread1、askupdate1、leverage1、pipeline1、transfer1、density1、expand1/data、fullowner1 |
| m68cadence1 | cadence_feedback | scoped1、askplan1、askupdate1、leverage1、pipeline1、transfer1、density1、expand1/data、fullowner1 |

表中 M 作业名省略 m68 前缀，各名称对应已核验的运行目录。按原作业中的依赖文件逐行验证各上游 done.json，路径迁移后在新输出目录重建 dependencies，保留原摘要和绝对文件名的映射。使用 `python -B -m experiments.E4_68M_relations.<模块>`。额外要求见各回执对应的 launch.sh。仅拟合和设备审计使用 GPU。拟合执行前只让进程读取指定训练侧资料。拟合封存后才运行评分，评分的实例掩码、完整深度与真值不回写模型。跨历史比较只在评分时配对。

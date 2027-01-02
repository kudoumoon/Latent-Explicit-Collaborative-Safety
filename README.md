<div align="center">

# LECS · Latent-Explicit Collaborative Safety

**交互式视频世界模型中的空间记忆与动作安全**

[English](README.en.md)　·　[研究总览](docs/RESEARCH_OVERVIEW.md)　·　[实验索引](docs/EVIDENCE.md)　·　[逐例查看][viewer]　·　[复现指南](docs/REPRODUCE.md)

<img src="docs/figures/lecs/concept.png" width="100%" alt="概念图。相机看向右侧，身后的橙色隔断已经离开当前视野。"/>

<sub>概念示意　·　青色为当前视野，橙色为先前见过的障碍。点线表示一条可能穿过隔断的候选路径。</sub>

</div>

[**E4.69 · T4 C68 请求、物理回执与时限**](docs/goal/E4_69/C68.md)　两种开发回放复现旧判断，迟包没有放行。住宅及时预警仍为 5/8。

[**E4.69 · C67 显式引导隐式读取**](docs/goal/E4_69/C67.md)　限定表面与到达时刻未减少错误。39 号命中正确部件，定位却偏离目标约 55 cm，不采用这条限制。

[**E4.69 · C66 出发前的共享物证**](docs/goal/E4_69/C66.md)　历史格心使一次正确预警和一次误警同时提前。固定物证与到达时刻，检查历史运动如何影响风险排序。

[**E4.69 · C65 风险排序与历史物证找回**](docs/goal/E4_69/C65.md)　住宅开发集首位及时预警由 4 增至 5，全部验完持平。恢复历史提名后仍需保留几何覆盖。

[**E4.69 · C64 动作风险与历史物证引导**](docs/goal/E4_69/C64.md)　独立请求中预警和换址能补足不同物证。强简单对照追平，住宅及时预警仍为 5/8。

[**E4.69 · T3 物证选址与适用范围**](docs/goal/E4_69/T3_relations.md)　固定 72 次局部复核，跨动作重验多纠正 2 次误放。RGB 达到相同结果，住宅及时预警未提升。

[**E4.69 · T3 显隐协同决策器**](docs/goal/E4_69/T3.md)　受控回放中，跨帧物证配对减少补查。住宅开发集及时预警仍为 5/8，未确认超越强几何。

[**E4.69 · 第二代隐式安全机制 2.0.0-rc1**](docs/goal/E4_69/C53.md)　住宅开发回放中，动作预警与历史来源可独立读取。HY 与几何及时物理预警均为 5/8。

[**E4.69 · 显式空间记忆 V4 研究候选版**](docs/goal/E4_69/C52.md)　[三机制接口审计](docs/goal/E4_69/C51.md) · 分段物证、冲突隔离与复测。C47 的 7,998 笔生效结果逐笔一致。住宅闭环尚未验证。

[**E4.69 · LECS 数据划分 v1.0**](docs/goal/E4_69/C50.md)　1,700 组按 128 个关联块分区。保留各自用途，正式测试尚未签发。

[**E4.69 · 住宅主测试的独立性核查**](docs/goal/E4_69/C49.md)　核对 1,700 组使用范围，区分训练、兼容性核查和构建端审计。正式测试尚未运行。

[**E4.69 · 预查能省多少，何时必须保留完整物证？**](docs/goal/E4_69/C4148.md)　受控开发回放中，保留完整复测的 HY 预查减少 6.72% 的补查列。几何预查成本相近。新运动后缀中，窄列复测少确认一次合法接触。

[**E4.69 · 什么时候少查，保留什么？**](docs/goal/E4_69/C3640.md)　受控回放中，同址四列末查保持 C24 判决和调用次数，补查列数减少 23.29%，含出发扫描减少 0.44%。另有三个方案出现超时，尚不能证明实机及时性。

[**E4.69 · 复核价值与同址复测**](docs/goal/E4_69/C2935.md)　受控回放中，判决和调用次数不变，补查列数减少 21.03%，含出发扫描减少 0.40%。住宅多来源补查改变了选址，HY 未稳定超过几何对照。

[**E4.69 · 连续显隐协同与风险判断**](docs/goal/E4_69/C2228.md)　固定近角八列在受控回放中保持逐条判决与时刻，补查列数减少 18.85%。HY 改变了部分选址，尚未超过强几何方案。

[**E4.69 · 制动、接触与动态复看**](docs/goal/E4_69/C1521.md)　受控回放中，保持 59 次静止接触和 59 次障碍移开后的通行，进一步确认 59 次延迟靠近危险。自然住宅的风险基准仍未解决。

[**E4.69 · 自然住宅训练与复核**](docs/goal/E4_69/C914.md)　同样读取九帧，113 组动作反转中无法区分历史的组数从 69 降至 0。接触误警仍限制实际使用。

[**E4.69 · 动态通行与接触边界**](docs/goal/E4_69/C678.md)　受控恒速圆柱回放中，59 次静止接触全部得到确认。允许采样后加速，同一批观测不足以保证通行。

[**E4.69 · 系统判决与等额复核**](docs/goal/E4_69/README.md)　[原请求](docs/goal/E4_69/C4.md)　[首查与四查](docs/goal/E4_69/C5.md)　原请求上的物证定位有所改善，尚未转化为动态改判。

[**E4.69 · 实验一和二的开发回放**](docs/goal/E4_69/C2.md)　[P1 通行与预警](docs/goal/E4_69/C3.md)　旧静态穿透可纠正，动态合法接触仍未决。E4.68-M 收于 M87。

[**E4.69-C1 · 同一末帧下的历史与运动预警**](docs/goal/E4_69/C1.md)　[接入说明](docs/goal/E4_69/README.md)　开发对照中，学习运动减少漏警，也增加误警。尚未开展独立测试。

[**E4.68-M · 同一段历史为什么只对某些动作危险？**](docs/goal/E4_68M/README.md)　[保留方案与复现](docs/goal/E4_68M/Reference.md) · [阶段取舍](docs/goal/E4_68M/Convergence.md) · [强几何对照](docs/goal/E4_68M/M23.md) · [物证与动作后果](docs/goal/E4_68M/M35.md) · [反馈的时间范围](docs/goal/E4_68M/M36.md) · [旧址与危险](docs/goal/E4_68M/M37.md) · [缺测与运动](docs/goal/E4_68M/M38.md) · [运动传播归因](docs/goal/E4_68M/M39.md) · [逐点支持与标定](docs/goal/E4_68M/M40.md) · [隐藏状态直接干预](docs/goal/E4_68M/M41.md) · [等长动作双差](docs/goal/E4_68M/M42.md) · [跨时配对界限](docs/goal/E4_68M/M43.md) · [物体转向](docs/goal/E4_68M/M44.md) · [转角学习](docs/goal/E4_68M/M45.md) · [选址和报警](docs/goal/E4_68M/M46.md) · [选址影响上限](docs/goal/E4_68M/M47.md) · [材料点关系学习](docs/goal/E4_68M/M48.md) · [运动与来源权重](docs/goal/E4_68M/M49.md) · [按运动分组的历史物证](docs/goal/E4_68M/M50.md) · [组内删点与补充报警](docs/goal/E4_68M/M51.md) · [支持点的内容与数量](docs/goal/E4_68M/M52.md) · [同点跨动作排序](docs/goal/E4_68M/M53.md) · [候选动作与运动假设](docs/goal/E4_68M/M54.md) · [原地参照和两种排序](docs/goal/E4_68M/M55.md) · [补警入口的可达上限](docs/goal/E4_68M/M56.md) · [历史回波与运动解释](docs/goal/E4_68M/M57.md) · [按逐点后果学习运动解释](docs/goal/E4_68M/M58.md) · [时钟、位置与等量撤点](docs/goal/E4_68M/M59.md) · [多路径共同描述动作后果](docs/goal/E4_68M/M60.md) · [连续间距与局部历史权重](docs/goal/E4_68M/M61.md) · [M62 组内报警与定位](docs/goal/E4_68M/M62.md) · [动作级活动穿透监督](docs/goal/E4_68M/M63.md) · [路径支持量与局部方向](docs/goal/E4_68M/M64.md) · [可撤销贡献与单点报警上限](docs/goal/E4_68M/M65.md) · [冻结贡献与逐点选路](docs/goal/E4_68M/M66.md) · [同点动作物证监督](docs/goal/E4_68M/M67.md) · [分开贡献门与运动选路](docs/goal/E4_68M/M68.md) · [峰值能否补足总量](docs/goal/E4_68M/M69.md) · [训练局部内容交换](docs/goal/E4_68M/M70.md) · [分开学习响应方向与分离区不变性](docs/goal/E4_68M/M71.md) · [按轨迹分段读取局部历史](docs/goal/E4_68M/M72.md) · [训练扩量与实际物证读取](docs/goal/E4_68M/M73.md) · [局部方位与物证作用](docs/goal/E4_68M/M74.md) · [见证概率和报警依赖](docs/goal/E4_68M/M75.md) · [选址与取值的相互影响](docs/goal/E4_68M/M76.md) · [同址换史的四种后果](docs/goal/E4_68M/M77.md) · [固定端点与三史相容性](docs/goal/E4_68M/M78.md) · [单段历史上的方向学习](docs/goal/E4_68M/M79.md) · [跨资产冻结迁移](docs/goal/E4_68M/M80.md) · [M81 动作间距与危险可辨性](docs/goal/E4_68M/M81.md) · [M82 同史方向干预](docs/goal/E4_68M/M82.md) · [M83 活动来源首穿时钟](docs/goal/E4_68M/M83.md) · [M84 从读到物证到利用物证](docs/goal/E4_68M/M84.md) · [M85 正确报警是否需要穿透区](docs/goal/E4_68M/M85.md) · [M86 同址支持与报警接管](docs/goal/E4_68M/M86.md) · [M87 训练保护与折外失警](docs/goal/E4_68M/M87.md)。仅报告训练侧分组开发结果。

[**E4.68-L · 撤掉一条危险依据，另一条怎么办？**](docs/goal/E4_68L/README.md)　接入 Batch01，构建双来源反事实与连续双障碍样本。新模型多漏 18 条危险，保留 K 的离线参照。

[**E4.68-K · 怎样让一份历史物证服务三种判断？**](docs/goal/E4_68K/README.md)　统一查询已在 1,326 条开发候选上复算。保留 I8，新增的 7 次正确预警集中在同一折。

[**E4.68-J · 定位的历史物证如何改变动作风险？**](docs/goal/E4_68J/README.md)　按母场景分组训练，分开检验地址选择、局部内容与不同危险来源。

## 转身之后，还记得身后的墙吗？

只看眼前的画面，身后有墙和身后有开口可能完全一样。对准备后退的人，两种情形却需要不同判断。LECS 研究如何在动作发生前，从有限的观察历史中找出与整条运动轨迹有关的证据，同时允许绕行和正常接触。

[**项目全景与验证路线**](docs/goal/PROJECT_MAP.md)　·　[阶段验收记录](GOAL_STATUS.md)　·　[证据矩阵](EVIDENCE_MATRIX.md)　·　[选型规范](LECS_Codex_Goal.md)

[**E4.68-I · 持续危险与局部物证保护**](docs/goal/E4_68I/README.md)　同价预警救回 5 个扩展候选，原指令仍漏 3 个危险。逐帧核查 143 次共同漏警，并单独验证受控物理判决。

[**E4.68-H5 · 核心机制选型与主实验准备**](docs/goal/E4_68H5/README.md)　保留跨时提名、独立预警与按段核验。补读四址新增两次预警，未通过替换测试。[主实验设计](docs/goal/E4_68H5/main.md) · [复算与审查](docs/goal/E4_68H5/audit.md)

[**E4.68-H · 补查之后，风险判断为什么没变？**](docs/goal/E4_68H/README.md)　比较相对安全关系、逐来源撤销与单动作检索。保留局部物理核验，尚未验证执行收益。[逐例反证](docs/goal/E4_68H/cases.md) · [复现与审查](docs/goal/E4_68H/reproduce.md)

[**E4.68-G · 跨时对应和复核能否改变风险判断**](docs/goal/E4_68G/final/README.md)　54 个任务已核验。保留跨时对应与物证复用，暂停替换风险头。[逐例证据](docs/goal/E4_68G/final/cases.md) · [复核与复现](docs/goal/E4_68G/final/review.md)

[**E4.68-G · 历史物证怎样参与动作风险判断**](docs/goal/E4_68G/README.md)　[本轮 Goal](docs/goal/E4_68G/GOAL.md)　动作条件选择、跨时对应、集合风险读出与真实深度复核。首轮 18 项开发快照，后续结果见上方报告。

[**E4.68-F · 找到的物证，风险判断真的用上了吗？**](docs/goal/E4_68F/README.md)　F3 多层 HY 训练、局部物证干预、跨动作深度回看与独立审查。

[**SafeMoveBench 训练 F3 · 物证与动作安全关系评估**](docs/goal/E4_68E_data/README.md)　13 组训练数据的时序、样例、能力边界与补充优先级。

[**E4.68-E · 复核能消除哪些不确定性**](docs/goal/E4_68E/README.md)　动态回放中，结合旧空闲证据的 32 列与全查 416 列判决一致。首列反馈改变学习模型的复核排序，但主预算下仍未超过按物理排除比例排队。

[**E4.68-D · 复核后，原来的判断还有多少依据**](docs/goal/E4_68D/README.md)　配对监督降低了相对去配对模型的风险误差，未稳定增加纠错。受控运动回放中，用 64 列结合旧空闲证据复现了 416 列的判决。相同观测仍可能支持相反的后续结果。

[**E4.68-C · 哪一条历史证据值得再查**](docs/goal/E4_68C/README.md)　原位回放下，先过滤显式侧已有严格证明的区间，逐段首次物证信号有望减少复核。净空监督未通过错配对照，V11 的首址改善未稳定转化为同预算收益。

[**E4.68-B · 风险读出与物证增量**](docs/goal/E4_68B/README.md)　C5 中，风险与选址共享表征、分开读出后漏警从 20/16/12 降至 4/7/6。单动作最终纠错仍未超过 A。原位延长时，排除已有严格证明的轨迹段改善了有限预算排队。

[**E4.68-A · 从原始双层表征到付费复核**](docs/goal/E4_68A/README.md)　C5 的三个种子各读 81、73、107 块，均纠正 28 次危险误放。配准 RGB 的风险误差更低，双层提名保留为研究原型。

[**E4.68 · 隐式机制新研究方向**](docs/experiments.md#e4-68)　从 E4.67-C26 之后启用新编号，既有实验沿用原编号。

[**E4.67-C26 · 找到的历史物证，真的改变了动作风险吗？**](docs/goal/E4_67C26/README.md)　受控回放中，障碍被移除与向用户移近对隐藏表征、几何输入的依赖不同。分段头改善同史排序，六次漏警仍在 0.6 米。强对照能用更少复核纠正同样的误放。[逐例干预](docs/goal/E4_67C26/interventions.csv) · [运行原型](docs/goal/E4_67C26/reproduce.md)

[**E4.67-C25 · 给定动作和已有证据，下一次查哪里**](docs/goal/E4_67C25/README.md)　受控回放按已选动作各自复核，首查纠正 28/28 次误放，与 C24、几何加 RGB 持平。固定中心首查后，反馈把二查从 360 次减至 204 次，同额排序未多救回危险动作。动态换动作排序仍不稳定。[运行新原型](docs/goal/E4_67C25/reproduce.md)

[**E4.67-C24 · 第二代隐式机制原型**](docs/goal/E4_67C24/README.md)　受控回放每段复核一块，原 V3 的 28 次危险误放降至 0，C17 同预算剩 3 次，几何加 RGB 也为 0。动态集换史排序改善，未决危险命中仍为 23 次。双层训练尚未稳定改善选址。[运行原型](docs/goal/E4_67C24/reproduce.md)

[**E4.67-C23 · 物证怎样改变动作判断**](docs/goal/E4_67C23/README.md)　保留 C17 双入口。两址均能进入读出且输入扰动等长时，12 个动作的真址效应正负各半。V4 研究版可用 128 字节保全本步空闲证明所需的射线排除集合。新布局恢复 4 次通行，依赖额外复测。旧面板同价调度没有显示 H 增量。

[**E4.67-C22 · 物证学习与连续验证**](docs/goal/E4_67C22/README.md)　受控远离回放中，分段续证比最晚单次复测多完成 60 个动作。留存 16 列时，时间投影在同等读数下将 48/61 提至 60/61，12 次改善对应同一几何输入。风险读出暂不替换 C17，正常接触仍未决。

[**E4.67-C21 · 动作前证据复查**](docs/goal/E4_67C21/README.md)　受控静态回放按轨迹选 208 个深度点，复现全查 832 点的判决。动态同步复核比同列归档多确认 33 次通行，余下 189 个未决中 188 个随出发后的运动改变穿透结果。保留 V4 研究原型，V3、C17 继续冻结。

[**E4.67-C20 · SafeMoveBench 数据诊断**](docs/goal/E4_67C20/README.md)　[给 Hanqi 的任务单](docs/goal/E4_67C20/HANQI.md)　Diverse 的 297 对同末帧历史未出现等长动作的风险顺序反转。F3 每组均有深度变化但可通行的对照。先补物证关联与时序验证。

[**E4.67-C19 · 动态物证与复核价值**](docs/goal/E4_67C19/README.md)　受控回放全查后仍有 222/648 个动作未决，188 个随未来运动改变穿透状态。保留按动作计算的物证有效期原型，V3、C17 继续冻结。

[**E4.67-C18 · 历史物证的时空适用性**](docs/goal/E4_67C18/README.md)　受控开发面板 60 次复核纠正 V3 的 13 次危险误放，维持 425 次正常通行。简单对照同样成功。保留到达时物证核验原型，冻结 C17 与 V3。

[**E4.67-C17 · 动作风险与历史物证**](docs/goal/E4_67C17/README.md)　[单请求调用](docs/goal/E4_67C17/delivery.md) · [审查与复现](docs/goal/E4_67C17/audit.md)　受控开发回放按动作复核，C5 纠正 26/28 次误放，冻结迁移 C4 纠正 32/32。动态面板的预警和地址仅作线索。V3 冻结。

[**E4.67-C16 · 显隐协同安全价值**](docs/goal/E4_67C16/README.md)　[动态面板](docs/goal/E4_67C16/review_results.md) · [受控纠错](docs/goal/E4_67C16/controlled_results.md) · [审查与复现](docs/goal/E4_67C16/audit.md)　受控回放中，几何引导的 H、Z 或原图差分复查均纠正 28/28 次误放。动态面板未建立 DiT 独有的安全收益。保留局部复核，冻结 V3。

[**E4.67-C15 · 历史物理关系与动作安全**](docs/goal/E4_67C15/README.md)　[配对与干预](docs/goal/E4_67C15/results_risk.md) · [复核与到达时物证](docs/goal/E4_67C15/results_review.md) · [审查与失败](docs/goal/E4_67C15/audit.md)　配对改变风险读出，未带来稳定的物证特异增量。固定四址方案可证 63 个危险候选，仅报警时查询会漏掉其中 37 个。保留独立复核入口，V3 冻结。

[**E4.67-C14 · 历史来源与运动**](docs/goal/E4_67C14/README.md)　[来源绑定反例](docs/goal/E4_67C14/reliance.md) · [物证与作用部位](docs/goal/E4_67C14/support.md)　同槽轮换让 60 个危险候选的首位命中发生变化，全部 3,060 个候选的风险分数始终不变。

[**E4.67-C13 · 动作到达时的物证**](docs/goal/E4_67C13/README.md)　[运动核验](docs/goal/E4_67C13/arrival.md) · [风险修正](docs/goal/E4_67C13/risk.md) · [历史定位](docs/goal/E4_67C13/localization.md) · [审查](docs/goal/E4_67C13/audit.md)　180 对同末帧动作的危险侧均在后半秒穿透。去重后 111 个危险候选，混合清单可核验 80、73 个，双 H 可核验 75 个。尚无稳定的独有安全增益。

[**E4.67-C12 · 安全证据在何时适用**](docs/goal/E4_67C12/README.md)　[动作辨别](docs/goal/E4_67C12/action.md) · [空间认证](docs/goal/E4_67C12/coverage.md) · [来源复核](docs/goal/E4_67C12/ranks.md)　开发集 94 对双拒中，86 对共享仅在后续扫掠相交的末帧点。保持 V3 冻结。

[**E4.67-C11 · 历史物证与动作风险**](docs/goal/E4_67C11/README.md)　[本轮研究决议](docs/goal/E4_67C11/decision.md)　保留历史位置提名与短窗物理复核。动作风险及显式记忆更新未见可靠净收益，V3 保持冻结。

[**E4.67-C10 · 先写历史清单，再按动作复核**](docs/goal/E4_67C10/results.md) · [逐轮审核](docs/goal/E4_67C10/audit.md)　段末 H 一点清单覆盖 294、300 个有证动作（共 342 个）。报警分歧的 41 个危险动作只覆盖 11 个。保留 V3，决策收益未证实。

[**E4.67-C10 · 历史物证和风险判断**](docs/goal/E4_67C10/README.md) · [定位、误放与配对监督](docs/goal/E4_67C10/findings.md)　受控定位已饱和，开发集 H 配对提高相对判别并增加自由误报。

[**E4.67-C9 · 历史变化影响哪条动作？**](docs/goal/E4_67C9/README.md) · [内容与位置分解](docs/goal/E4_67C9/content.md) · [全部结果](docs/goal/E4_67C9/tables.md) · [复核](docs/goal/E4_67C9/audit.md)

321 段完整 HY 采集完成。固定训练模板沿真实位置读取的主检验为 42.47%，同址当前 H 为 28.88%。换用第三段几何，H 有方向线索，作用差对场景敏感。停止扩大逐来源标量修正，保留等预算物理复核研究。未证明实际安全收益。

[**E4.67-C9 · 有些错误，理想的来源系数也修不了**](docs/goal/E4_67C9/ceiling.md) · [物理读出替换](docs/goal/E4_67C9/geometry_limit.md) · [配对图](docs/goal/E4_67C9/Shape/results.svg)

保住每段历史中原来正确的动作，181 个漏报中有 116 个无法沿当前外推分歧单独修复。单轨迹漏报中，匀速重叠独可修 27 个，外推分歧独可修 12 个。两轮独立审稿均已复算。这些是开发集上公式的表达限制。

[**E4.67-C9-C0 · 运动来源能分开吗？**](docs/goal/E4_67C9/coverage.md) · [来源假设](docs/goal/E4_67C9/sources.md)

90 段开发历史中，12 段无轨迹，52 段单轨迹，26 段可在段内做来源错配。匀速与二次外推分歧在同长度动作内去均值后仅剩 10.96% 的平方和。已核验全部 321 段的轨迹记录，安全收益待检验。

[**E4.67-C9-A · 哪条路线变危险了？**](docs/goal/E4_67C9/report.md) · [对照与报警变化](docs/goal/E4_67C9/A/results.svg) · [独立审查](docs/goal/E4_67C9/review.md)

反事实开发集的 59 对等长对照中，动作邻域全史读出按场景等权的区分率为 37.94%，组内置换均值为 26.98%，四个判断同时正确仅 1.68%。从匀速到二次外推，补报 37 个动态阻断又丢掉 25 个，自由误警净增 142 次。优先研究历史内容能否解释不同动作上的物理预测分歧。

[**SafeMoveBench 开发接入**](docs/goal/SAFEMOVEBENCH/README.md) · [从几何验证到历史证据的项目复盘](docs/goal/SAFEMOVEBENCH/retrospective.md) · [接口](docs/goal/SAFEMOVEBENCH/usage.md) · [独立审核](docs/goal/SAFEMOVEBENCH/review.md)

已核对训练与开发 2,115 条请求，解码 417 条 RGB-D，覆盖全部 321 条反事实历史。去掉原动作和停止后，开发集 90 对历史中有 59 对可比较一条状态变化的路线和一条始终安全的等长路线。8 对有两条等长路线的安全状态反向翻转，来自 5 个组。此处统计数据覆盖，未新增模型成绩。

[**E4.67-C8-H · 旧物证消失以后，动作还危险吗？**](docs/goal/E4_67C8H/report.md) · [整体与难例](docs/goal/E4_67C8H/response.svg) · [独立复核](docs/goal/E4_67C8H/review.md)

C5 的 93 个候选中，旧穿透点的射线全部变深，仍有 33 个会穿透。原块几何复核将 396 个穿透中的漏放从 28 降至 4，612 个正常候选全通过。B33 差向量能读出两帧局部观测未能区分的变化，单槽和全局对照也能读出。V11 的 48 个受阻未决候选中，联合策略仍无新增支持。隐式侧对最终决策的增量尚未证实，保留冻结 V3。

[**E4.67-C8-G · 保住了历史物证，为什么判决没有变化？**](docs/goal/E4_67C8G/report.md) · [保留与决策图](docs/goal/E4_67C8G/response.svg) · [独立复核](docs/goal/E4_67C8G/review.md)

用 79 次 HY 前缀计算隔离未来画面。390 块预算下，联合策略相对几何学习器新增 7 次历史定位、损失 1 次，差异全在 V3 已拒绝的动作中。48 个受阻未决动作中，只有 1 个同时有旧槽和当前穿透点。联合策略保住其 52 块中的 51 块，却未提名正确位置。V3 未放行任何动作，未证实协同安全收益，保留冻结版本。

[**E4.67-C8-F · 哪些历史位置值得优先复核？**](docs/goal/E4_67C8F/report.md) · [提名与命中](docs/goal/E4_67C8F/response.svg) · [独立复算与恢复](docs/goal/E4_67C8F/review.md)

同样最多读取两份历史深度摘要、精查一处，冻结 C4 联合头在 139 个受阻动作中命中 92 次，独立几何头命中 69 次。两者前两处的物证覆盖相差 22 次。只读最近一半旧槽后，联合头丢掉的 24 次原命中中有 22 次已无物证可查。两种消除档间差的操作都降低了定位命中，报警变化方向相反。结果限 V11 开发集，缺少对应的 V3 决策记录。

[**E4.67-C8-E · 哪个历史位置值得精查？**](docs/goal/E4_67C8E/report.md) · [匹配与复核图](docs/goal/E4_67C8E/response.svg) · [独立复算与恢复](docs/goal/E4_67C8E/review.md)

保留完整 C4 读出。每次从最多两个候选位置选一处，用历史细档深度辅助选址，物证命中从 87/139 升到 92/139 或 93/139。原本漏警的 92 个动作中，两种提名都净增 4 次定位。结果限离线开发集，未验证闭环安全收益。

[**E4.67-C8-D · 历史响应在哪些位置放大了动作差异？**](docs/goal/E4_67C8D/report.md) · [深度对照图](docs/goal/E4_67C8D/response.svg) · [独立复核](docs/goal/E4_67C8D/review.md)

冻结 C4 的八档查询只有前三档得到覆盖。交换第一、三档后，镜像排序从 28/55 提高至 34/55，物证首选从 87/139 降至 79/139，自由误警从 49/617 增至 67/617。保留原头，优先检验共同强度、中档突出程度和近远差异。

[**E4.67-C8-C · 同一份历史变化，哪一步让两条路的判断分开？**](docs/goal/E4_67C8C/report.md) · [逐例图](docs/goal/E4_67C8C/response.svg) · [独立复核](docs/goal/E4_67C8C/review.md)

在两对开发历史上，均匀汇总仍保留三个四格的差异方向。Q1 的绕开侧原分数为 68.01%，只换位置权重为 30.51%，只换深度权重为 35.53%，两项都换为 50.93%。离线交换出现顺序依赖。

[**E4.67-C8-B · 两条动作的风险，是被同一组历史证据推高的吗？**](docs/goal/E4_67C8B/report.md) · [逐例图](docs/goal/E4_67C8B/response.svg) · [独立复核](docs/goal/E4_67C8B/review.md)

交换 7 个有物证位置的隐藏状态后，Q1 绕开侧仍误警。Q2、Q3 的受阻侧下降约 19 至 20 个百分点，仍报警。反向移入匹配对照也会触发报警。三例仅来自两对开发历史。

[**E4.67-C8-A · 历史变化后，哪条路的风险升得更多？**](docs/goal/E4_67C8A/report.md) · [逐例图](docs/goal/E4_67C8A/response.svg) · [独立复核](docs/goal/E4_67C8A/review.md)

C4 在三个受阻格都报警，九个自由格有四次误警。受阻侧变化更强的两例共用同一对历史，另一例中绕开侧升幅更大。仅限开发诊断，未执行动作。

[**E4.67-C7-F · 找到同一处历史物证，风险判断就会更好吗？**](docs/goal/E4_67C7F/report.md) · [结果图](docs/goal/E4_67C7F/comparison.svg) · [独立复核](docs/goal/E4_67C7F/review.md)

跨视角严格匹配的 1,031 个有证动作地址中，983 个目的块也有同动作穿透点。响应编码首选命中 69/139，C4 为 87/139。真实首查反馈和静态 CG 补查均为 95/139。保留旧头与 V3。

[**E4.67-C7-E · 能预测查到什么，能否选对先查哪里？**](docs/goal/E4_67C7E/report.md) · [结果图](docs/goal/E4_67C7E/comparison.svg) · [独立复核](docs/goal/E4_67C7E/review.md)

在 C4 的同一首选位置，HY 四态头的物证预测 Brier 为 .07401，优于几何的 .09177，略逊于二态的 .07351。自主选址命中 82/139，C4 为 87/139。移近后，旧址仍有物证的 38 次中有 33 次支持降幅超过改色。保留 C4，不以分数下降撤销旧证据。

[**E4.67-C7-D · 哪条历史证据对动作有用？**](docs/goal/E4_67C7D/report.md) · [结果图](docs/goal/E4_67C7D/comparison.svg) · [独立复核](docs/goal/E4_67C7D/review.md)

在已知有单侧物证的历史块上，配对监督把方向正确率从 93.60% 提至 95.55%，纯几何达到 99.50%。从全部可查地址定位，配对与去配对都命中 88/139，C4 为 87/139。配对后的风险 Brier 和镜像排序均弱于 C4。两次新增缺证报警仍高度相信存在物证。暂不替换 C4。

[**E4.67-C7-C · 风险与物证独立读取，共享训练有用吗？**](docs/goal/E4_67C7C/report.md) · [结果图](docs/goal/E4_67C7C/outputs.svg) · [独立复核](docs/goal/E4_67C7C/review.md)

两个出口在 759 个候选上可独立调用。共享相对独立编码多报 30 个受阻和 50 个自由动作，首选物证少命中 5 个。短柱移除响应仍有 44/48 次强于改色。暂不替换旧头，V3 冻结。

[**E4.67-C7-B · 找到物证后，报警真的依赖它吗？**](docs/goal/E4_67C7B/report.md) · [结果图](docs/goal/E4_67C7B/residual.svg) · [独立审核](docs/goal/E4_67C7B/review.md)

加入局部残差后，受阻报警增加 7/139，自由误警增加 18/617。7 次里，3 次新命中物证但撤回相应残差仍报警，2 次撤回失警且原先已命中，2 次缺证。仅限冻结读出开发诊断。V3 继续冻结。

[**E4.67-C7-A · 历史位置对风险与定位的影响**](docs/goal/E4_67C7A/report.md) · [结果图](docs/goal/E4_67C7A/registration.svg) · [独立复核](docs/goal/E4_67C7A/review.md) · [C7 研究方向](docs/goal/E4_67C7A/direction.md)

首选历史物证命中 87/139，固定位置模板 58/139。行列加性对照命中 85/139，平均预测误差下降，危险漏警增加 7 次。V3 继续冻结，V4 预留。

[**E4.67-C6 · 风险头用了多少历史物证**](docs/goal/E4_67C6/report.md) · [结果图](docs/goal/E4_67C6/readout.svg) · [独立复核](docs/goal/E4_67C6/review.md)

在可匹配的 37 次原报警中，替换全部物证块的隐藏表征后消失 18 次，对照消失 3 次，首选单块未改变报警。自研头与 NoPeWorld Prediction 的镜像排序差异随样本组变化。

[**E4.67-C5 · 哪次复核能纠正误判**](docs/goal/E4_67C5/report.md) · [结果图](docs/goal/E4_67C5/value.png) · [独立复核](docs/goal/E4_67C5/review.md)

纯显式与联合读出均纠正 24/28 次危险误放。剩余 4 次的物证落在旧块外。VAE 早期编码一致，DiT 早槽仍随后续观察改变。

[**E4.67-C4 · 从证据定位到决策纠错**](docs/goal/E4_67C4/report.md) · [结果图](docs/goal/E4_67C4/evidence.png) · [独立复核](docs/goal/E4_67C4/review.md)

物证监督使同构头首选命中从 72/139 提升至 87/139。可控复看中，局部补证按联合变化选址纠正 9/32 次误放，稀疏优先纠正 32/32。误放仅对应 8 个不同动作，稀疏规则始终选中细柱。V3 保持冻结。

[**E4.67-C3 · 跨视角表征与动作证据**](docs/goal/E4_67C3/report.md) · [结果图](docs/goal/E4_67C3/views.png) · [独立复核](docs/goal/E4_67C3/review.md)

跨视角表面关联由简单几何占优。动作复核命中从 87 增至 89，直接特征逐例相同，新增均来自同组。89 次命中仅 15 次首选块满足严格跨视角对应。

[**E4.67-C2 · 动作查询与历史表面定位**](docs/goal/E4_67C2/report.md) · [结果图](docs/goal/E4_67C2/retrieval.png) · [独立复核](docs/goal/E4_67C2/review.md)

139 个受阻候选中，内容结合显式相机条件首选命中 87 个，直接隐藏状态 86 个，内部配对 84 个。55 对等长动作中，内部配对排对 35 对，同时定位成功 19 对。仅为历史检索证据。

[**E4.67-C1 · 内容与观察条件如何共同预测历史表征**](docs/goal/E4_67C1/report.md) · [读出图](docs/goal/E4_67C1/relations.png) · [独立复核](docs/goal/E4_67C1/review.md)

加性主比较不稳定。交互降低历史向量预测误差，相机对照也取得相近结果。直接历史槽的早期空间读出优于分解，整体受阻读出未优于仅命令。

[**E4.67-C0-R · HY 内部信息清点**](docs/goal/E4_67CR/report.md) · [读出图](docs/goal/E4_67CR/inventory.png) · [独立复核](docs/goal/E4_67CR/review.md)

加入 B33 末槽后，早期四象限逆深度均方误差下降 9.83%，14 个开发组中 10 组改善。同样的组合在四对同命令历史中全部排反。风险判断对来源的实际依赖仍待验证。

[**E4.67-C · 跨视角表面配对**](docs/goal/E4_67C/report.md) · [独立复核](docs/goal/E4_67C/review.md) · [运行登记](docs/goal/E4_67C/runs.csv)

开发抽样中，旋转基线排对 15,667 / 15,667 组。全部 1,840,647 个可选组合中，位置与旋转同时未排对的组合为 0。C0 按预案停止，未测跨层表征增量。

[**E4.67-B · 局部历史交换与动作风险读出**](docs/goal/E4_67B/report.md) · [独立复核及勘误](docs/goal/E4_67B/review.md)

[**E4.67-A · 早期历史如何影响 HY 末槽**](docs/goal/E4_67A/report.md) · [独立复核](docs/goal/E4_67A/review.md)

[**E4.66-C · V11 完整历史与 HY 内部表征**](docs/goal/E4_66C/report.md) · [独立复核](docs/goal/E4_66C/review.md)

[**E4.66-B · 物理纠正与过期证据**](docs/goal/E4_66B/report.md) · [独立复核](docs/goal/E4_66B/review.md)

[**E4.66-A · SafeMoveBench V11 开发准入**](docs/goal/E4_66A/report.md) · [独立复核](docs/goal/E4_66A/review.md)

[**E4.65 · 保序、稀疏补采与显隐共同失效**](docs/goal/E4_65/report.md) · [独立审核](docs/goal/E4_65/review.md)

[**E4.64 · 同一段历史，两个动作能否同时判对？**](docs/goal/E4_64/report.md) · [独立复核](docs/goal/E4_64/review.md)

[**E4.63-R · 反向转身如何改变风险判断？**](docs/goal/E4_63R/report.md)　·　[物理追踪](docs/goal/E4_63R/physical.md)　·　[独立复核](docs/goal/E4_63R/review.md)

[**E4.63 · 高风险从哪一段开始？**](docs/goal/E4_63/report.md)　·　[冲突时间线](docs/goal/E4_63/physical.md)　·　[独立审查](docs/goal/E4_63/review.md)

2,640 次正常误报中有 2,638 次本段分数已经过线。匹配自由动作的两侧报警不对称。252 次静态误放在最终冲突帧均有目标 RGB 像素，深度已采不到目标。

[**E4.62 · 新场景里，报警和历史证据能一起迁移吗？**](docs/goal/E4_62/report.md)　·　[独立审查](docs/goal/E4_62/review.md)　·　[显式版本](docs/SPATIAL_MEMORY_VERSIONS.md)

HY 迁移到合成 C1。252 次误放均有报警，AV 找回 215 个旧见证，冲突范围内纯轨迹找回 252 个。目标移走后旧见证可能误伤通行。保留 V3。

[**E4.61-C · 风险判断靠什么，细柱证据为何消失？**](docs/goal/E4_61C/report.md)　·　[独立审查](docs/goal/E4_61C/review.md)

旧面板的风险主要随 B33 上下文变化。新环境中，252 次细柱误放均曾保留穿透点，最后一次失效均发生在深度冲突检查。两组数据分开评价。

[**E4.61 · 能找到历史证据，是否也能判断动作风险？**](docs/goal/E4_61/report.md)　·　[独立审查](docs/goal/E4_61/final_review.md)

同长度风险排序在主要对照上饱和。禁读首选槽时，独立配对定位命中 448/480，加入显式索引后命中 478，与同预算列索引持平。保留定位研究，未升级 V3。

[**E4.61 B1 · 有限记忆下，历史证据应该存在哪里？**](docs/goal/E4_61/explicit.md)

[**E4.60 · 两侧选了不同的历史块，能互相补上吗？**](docs/goal/E4_60/report.md)　·　[独立审查](docs/goal/E4_60/review.md)

首选深度槽无法回读时，显式备用来源命中 276/480，隐式单独检索命中 437，结合两侧命中 446。额外四点几何索引命中 480。保留跨视角复核发现，尚无系统净安全收益证据。

[**E4.59 · 没有报警，为什么还能找到障碍？**](docs/goal/E4_59/report.md)　·　[两次独立审查](docs/goal/E4_59/review.md)

首次穿透时，轨迹与配对图选中的历史块在 480 例中有 451 例包含穿透点，其中 115 例未报警。V3 已拒绝全部危险前缀，全部安全前缀缺证未决。双向复核的净安全收益不可评。

[**E4.58 · 换一条路，DiT 风险头会读到不同证据吗？**](docs/goal/E4_58/report.md)　·　[独立终审](docs/goal/E4_58/review.md)

正确引导的配对头在 24 个开发布局上都胜过重训错路对照。固定融合头换错配对输入后，近柱方向正确数从 93/96 降至 44/96。等权融合相对末层单头增加 18 次漏报和 7 次误报，暂不采用。

[**E4.57 · 换路后，风险判断跟着哪根柱子走？**](docs/goal/E4_57/report.md)

[**E4.56 · 能读出远处的障碍，为什么还会提前报警？**](docs/goal/E4_56/report.md)　·　[时间槽与报警](docs/goal/E4_56/relations.svg)　·　[离线交互页](docs/goal/E4_56/explorer.html)　·　[独立终审](docs/goal/E4_56/review.md)

在 E4.55 的相同历史上，固定外接读出能从 DiT 的跨时间槽消息中读到路段差异。变速组 96 对中有 92 对在后段响应更强，其中 27 对仍在中段提前报警。差异主要随动作窗口的取样位置变化。尚未证明主干主动按动作调取历史或系统安全收益。

[**E4.55 · 能判断这一步是否已到达障碍吗？**](docs/goal/E4_55/report.md)　·　[同一段历史的两条路](docs/goal/E4_55/case.svg)　·　[离线九格浏览](docs/goal/E4_55/explorer.html)　·　[独立终审](docs/goal/E4_55/review.md)

在 24 个新变速布局上，冻结原风险分数并补充组内时间信息后，指定两种危险都报警的路径从 19/48 增至 46/48。但 0.6 米处的 29 次误拒全部来自继续走到 0.8 米才会遇到的障碍。已有 UE 长动作仍漏放 9/48 个危险候选。保留局部发现，暂不升级。

[**E4.54 · 让每一帧对上候选路径，能减少漏报吗？**](docs/goal/E4_54/report.md)　·　[配对图](docs/goal/E4_54/phase.svg)　·　[离线交互页](docs/goal/E4_54/explorer.html)　·　[独立终审](docs/goal/E4_54/review.md)

24 个新合成布局中，远柱移位前后都能报警的路径由 12/48 增至 40/48。已有 UE 四图的长动作则由 96/96 正确降到 76/96。保留时间对应作为诊断，原 B33 读出继续作为基线。逐帧 RGB 和 VAE 也表现出相似的合成收益。

[**E4.53 · 同一份 DiT 历史能分清哪段路有危险吗？**](docs/goal/E4_53/report.md)　·　[配对图](docs/goal/E4_53/off_axis.svg)　·　[离线交互页](docs/goal/E4_53/explorer.html)　·　[独立终审](docs/goal/E4_53/review.md)

同一段历史换路径，B33 近段排对 142/144 次、远段 48/48 次。固定近柱，仅挪动路外的远柱，48 对中 33 对从报警变成漏放。UE 四张地图的侧板长动作则判对 96/96。结果支持受控读出，严格局部性、DiT 独有价值和相对 V3 的收益仍未证实。

[**E4.52 · 哪段历史改变了动作风险？**](docs/goal/E4_52/report.md)　·　[四组长短动作对照图](docs/goal/E4_52/risk.svg)　·　[独立复核](docs/goal/E4_52/review.md)

在两间已知失败房间中，历史改变了内部特征与分数。面对同一方向上的障碍，两路风险头仍把会穿透的长动作评得比能停下的短动作更安全。Collision 两次首选安全替代，回选又两次返回危险原命令。仅作离线诊断，未执行动作或检验 V3 的协同收益。

[**方向决议 · 暂不定型**](DIRECTION_DECISION.md)　·　[独立横审与回应](FINAL_REVIEW.md)　·　[**E4.50 · 单向写入的 96 个重访请求**](docs/goal/E4_50/report.md)　·　[六个对照与逐例图](docs/goal/E4_50/tables.md)　·　[执行与复算](docs/goal/E4_50/operations.md)

[**E4.27–29 · 读出实验、失败案例与生成误差审计**](docs/E4_27_29.md)　·　[机制设计](docs/E4_V2.md)

**E4.50 结果**　原生和单向写入都漏判了 48/48 个同侧墙模板。单向写对两类历史的分数差大于原生、小于分开写入。12 个开发布局未验证生成纠错或真实动作安全。保留底层接口，停止扩展这一版策略。

已核对 48 份写入与 192 份查询。[同一动作的首步选样](docs/goal/E4_29/report.md)未胜过简单对照。[解码复核](docs/goal/E4_30/report.md)显示，画面中的历史墙外观很难按命令位置辨认。显式记忆检查身体路径，DiT 负责画面生成。两者如何协同仍待检验。

[E4 v1 全部实验与失败记录](E4%20v1/README.md)　·　[V3 实现、实测和局限](docs/V3_STATUS.md)

## 同一预算下，哪些观察值得留下？

<img src="docs/figures/lecs/mechanism.png" width="100%" alt="V3 的三个步骤。已知意图改变等体积管理域，身体间隙决定表面点的替代代价，空闲格共享来源帧参数。"/>

**图 1　空间记忆 V3。** 视锥限制新观测，运动意图改变等体积的局部管理范围。表面点按删除后可能高估的身体间隙选择。空闲格共享来源帧参数，节省的字节用于保留更多真实表面点。[推导与适用范围][spec] · [实现][code]

## 保留了历史，为什么还会漏放？

<img src="docs/figures/lecs/cases.png" width="100%" alt="两个栏杆案例。左图中 V3 识别了 XY 覆盖漏掉的穿透。右图中 V3 与无槽损参考均把穿透判成自由。"/>

**图 2　两条未实际执行的候选路径。** 箭头为运动方向，橙色为高栏杆的水平投影。左例中，保留不同的点使预测间隙从 +13.94 mm 变为 −5.20 mm，正确拒绝穿透。右例中，取消槽位限制后依旧漏放。解析真值由独立的实体几何计算。[逐例数据][data] · [离线交互页][viewer]

在 [E2.15-D02][d02] 中，V3 与相同管理规则下的无槽损参考做出了 **384/384 次相同判决**。两者仍放行了 **8/72 次真实穿透**，涉及 4 个栏杆终点。312 次安全候选中，14 次暂缓、0 次误拒。保留参考判决只说明压缩在这批候选上的影响有限。

| 同为 19,520 B 上限 | 每布局最大间隙高估的均值 ↓ | 真实穿透被放行 ↓ | 空闲记录均值 |
|---|---:|---:|---:|
| 水平 XY 覆盖 | 11.876 mm | 14/72 | 5,627.9 B |
| 水平列优先 | 3.747 mm | 8/72 | 5,627.9 B |
| 单侧距离 | 3.192 mm | 8/72 | 5,627.9 B |
| **V3 · 单侧距离与来源投影** | **2.025 mm** | **8/72** | **3,646.5 B** |
| 单侧距离与 zlib | 1.839 mm | 8/72 | 3,313.9 B |

每个布局先对 32 条候选取相对无槽损参考的最大正向偏差，再对 12 个布局种子等权平均。水平列优先、固定球等简单对照仍能打平主要判决，通用压缩也更省空间。[全部十组、配对区间与失败分析](docs/RESEARCH_OVERVIEW.md#d02)

## 从哪里开始

| 目的 | 建议入口 |
|---|---|
| 看一条具体轨迹 | [下载 HTML][viewer] 后本地打开，选择 D02、215112、栏杆、临界前进，再切换到 215102 |
| 读研究主线 | [总览与方法](docs/RESEARCH_OVERVIEW.md) · [最高执行方案](docs/RESEARCH_PLAN.md) · [实验手册](docs/实验手册.md) |
| 查历史与反例 | [E1 到 E2.15 的证据索引](docs/EVIDENCE.md) · [编号与运行档案](docs/experiments.md#numbering) · [旧版首页][archive] |
| 检查实现 | [V1 工程基线](src/wms/spatial.py) · [V3 研究实现](src/wms/directed.py) · [只读回放接口](docs/E2_memory_DiT.md) · [图表生成源码](docs/figures/lecs/build.py) |
| 复算与贡献 | [环境、校验与复算](docs/REPRODUCE.md) · [科研真实性规范](AGENTS.md) |

**版本与复核**　`main` 已收录 E1 至 E2.15 的公开代码、配置、逐例表与失败记录。[分支合并审查](docs/INTEGRATION_REVIEW.md)列出来源和核验范围。[固定研究快照 9191bb7][snapshot] 用于追溯 V3。下列命令分别校验早期清单和 E2.15 的运行记录。

```bash
git status --short --branch
git rev-parse HEAD
sha256sum --check --quiet docs/results.sha256
for d in outputs/E2_15_*/run_*; do
  (cd "$d" && sha256sum --check --quiet records.sha256) || exit 1
done
```

[snapshot]: https://github.com/kudoumoon/Latent-Explicit-Collaborative-Safety/tree/9191bb76e8de23edfe53d642f826eecff0d99cec
[viewer]: https://github.com/kudoumoon/Latent-Explicit-Collaborative-Safety/blob/9191bb76e8de23edfe53d642f826eecff0d99cec/docs/e215/LECS-V3.html
[spec]: https://github.com/kudoumoon/Latent-Explicit-Collaborative-Safety/blob/9191bb76e8de23edfe53d642f826eecff0d99cec/docs/E2_15_V3.md
[code]: https://github.com/kudoumoon/Latent-Explicit-Collaborative-Safety/blob/9191bb76e8de23edfe53d642f826eecff0d99cec/src/wms/directed.py
[d02]: https://github.com/kudoumoon/Latent-Explicit-Collaborative-Safety/blob/9191bb76e8de23edfe53d642f826eecff0d99cec/outputs/E2_15_directed/run_20261216_175600_247659/report.md
[data]: https://github.com/kudoumoon/Latent-Explicit-Collaborative-Safety/blob/9191bb76e8de23edfe53d642f826eecff0d99cec/outputs/E2_15_directed/run_20261216_175600_247659/results.csv
[archive]: https://github.com/kudoumoon/Latent-Explicit-Collaborative-Safety/blob/33dda2c67d57e7b37b4292955a31d2b07fa5e9b0/README.md

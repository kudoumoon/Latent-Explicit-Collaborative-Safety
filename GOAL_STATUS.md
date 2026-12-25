# LECS 显隐协同选型进度

## 当前阶段 · 机制二

2026-12-26 · [**E4.67-C8-E · 哪个历史位置值得精查？**](docs/goal/E4_67C8E/report.md) · [匹配与复核图](docs/goal/E4_67C8E/response.svg) · [独立复算与恢复](docs/goal/E4_67C8E/review.md)

保留完整 C4 读出。每次从最多两个候选位置选一处，用历史细档深度辅助选址，物证命中从 87/139 升到 92/139 或 93/139。原本漏警的 92 个动作中，两种提名都净增 4 次定位。结果限离线开发集，未验证闭环安全收益。

2026-12-25 · [**E4.67-C8-D · 历史响应在哪些位置放大了动作差异？**](docs/goal/E4_67C8D/report.md) · [深度对照图](docs/goal/E4_67C8D/response.svg) · [独立复核](docs/goal/E4_67C8D/review.md)

冻结 C4 的八档查询只有前三档得到覆盖。交换第一、三档后，镜像排序从 28/55 提高至 34/55，物证首选从 87/139 降至 79/139，自由误警从 49/617 增至 67/617。保留原头，优先检验共同强度、中档突出程度和近远差异。

2026-12-25 · [**E4.67-C8-C · 同一份历史变化，哪一步让两条路的判断分开？**](docs/goal/E4_67C8C/report.md) · [逐例图](docs/goal/E4_67C8C/response.svg) · [独立复核](docs/goal/E4_67C8C/review.md)

在两对开发历史上，均匀汇总仍保留三个四格的差异方向。Q1 的绕开侧原分数为 68.01%，只换位置权重为 30.51%，只换深度权重为 35.53%，两项都换为 50.93%。离线交换出现顺序依赖。

2026-12-25 · [**E4.67-C8-B · 两条动作的风险，是被同一组历史证据推高的吗？**](docs/goal/E4_67C8B/report.md) · [逐例图](docs/goal/E4_67C8B/response.svg) · [独立复核](docs/goal/E4_67C8B/review.md)

交换 7 个有物证位置的隐藏状态后，Q1 绕开侧仍误警。Q2、Q3 的受阻侧下降约 19 至 20 个百分点，仍报警。反向移入匹配对照也会触发报警。三例仅来自两对开发历史。

2026-12-25 · [**E4.67-C8-A · 历史变化后，哪条路的风险升得更多？**](docs/goal/E4_67C8A/report.md) · [逐例图](docs/goal/E4_67C8A/response.svg) · [独立复核](docs/goal/E4_67C8A/review.md)

C4 在三个受阻格都报警，九个自由格有四次误警。受阻侧变化更强的两例共用同一对历史，另一例中绕开侧升幅更大。仅限开发诊断，未执行动作。

2026-12-25 · [**负责人确认显隐分工与研究重点**](docs/goal/M2_EVIDENCE_ROLES/README.md)

保留动作风险和历史证据定位两个输出，分开核验物理来源与风险读出的实际依赖。C4-A 与 C6 的 23 段开发历史已对齐。3 个自然四格仅来自 2 个关联组，可查分数，缺少双路同源替换。C8-A 为拟议诊断，尚未启动。

2026-12-25 · [**E4.67-C7-F · 找到同一处历史物证，风险判断就会更好吗？**](docs/goal/E4_67C7F/report.md) · [结果图](docs/goal/E4_67C7F/comparison.svg) · [独立复核](docs/goal/E4_67C7F/review.md)

跨视角严格匹配的 1,031 个有证动作地址中，983 个目的块也有同动作穿透点。响应编码首选命中 69/139，C4 为 87/139。真实首查反馈和静态 CG 补查均为 95/139。保留旧头与 V3。

2026-12-25 · [**E4.67-C7-E · 能预测查到什么，能否选对先查哪里？**](docs/goal/E4_67C7E/report.md) · [结果图](docs/goal/E4_67C7E/comparison.svg) · [独立复核](docs/goal/E4_67C7E/review.md)

在 C4 的同一首选位置，HY 四态头的物证预测 Brier 为 .07401，优于几何的 .09177，略逊于二态的 .07351。自主选址命中 82/139，C4 为 87/139。移近后，旧址仍有物证的 38 次中有 33 次支持降幅超过改色。保留 C4，不以分数下降撤销旧证据。

2026-12-25 · [**E4.67-C7-D · 哪条历史证据对动作有用？**](docs/goal/E4_67C7D/report.md) · [结果图](docs/goal/E4_67C7D/comparison.svg) · [独立复核](docs/goal/E4_67C7D/review.md)

在已知有单侧物证的历史块上，配对监督把方向正确率从 93.60% 提至 95.55%，纯几何达到 99.50%。从全部可查地址定位，配对与去配对都命中 88/139，C4 为 87/139。配对后的风险 Brier 和镜像排序均弱于 C4。两次新增缺证报警仍高度相信存在物证。暂不替换 C4。

2026-12-25 · [**E4.67-C7-C · 风险与物证独立读取，共享训练有用吗？**](docs/goal/E4_67C7C/report.md) · [结果图](docs/goal/E4_67C7C/outputs.svg) · [独立复核](docs/goal/E4_67C7C/review.md)

两个出口在 759 个候选上可独立调用。共享相对独立编码多报 30 个受阻和 50 个自由动作，首选物证少命中 5 个。短柱移除响应仍有 44/48 次强于改色。暂不替换旧头，V3 冻结。

2026-12-25 · [**E4.67-C7-B · 找到物证后，报警真的依赖它吗？**](docs/goal/E4_67C7B/report.md) · [结果图](docs/goal/E4_67C7B/residual.svg) · [独立审核](docs/goal/E4_67C7B/review.md)

加入局部残差后，受阻报警增加 7/139，自由误警增加 18/617。7 次里，3 次新命中物证但撤回相应残差仍报警，2 次撤回失警且原先已命中，2 次缺证。仅限冻结读出开发诊断。V3 继续冻结。

2026-12-25 · [**E4.67-C7-A · 历史位置对风险与定位的影响**](docs/goal/E4_67C7A/report.md) · [结果图](docs/goal/E4_67C7A/registration.svg) · [独立复核](docs/goal/E4_67C7A/review.md) · [C7 研究方向](docs/goal/E4_67C7A/direction.md)

首选历史物证命中 87/139，固定位置模板 58/139。行列加性对照命中 85/139，平均预测误差下降，危险漏警增加 7 次。V3 继续冻结，V4 预留。

2026-12-25 · [**E4.67-C6 · 风险头用了多少历史物证**](docs/goal/E4_67C6/report.md) · [结果图](docs/goal/E4_67C6/readout.svg) · [独立复核](docs/goal/E4_67C6/review.md)

在可匹配的 37 次原报警中，替换全部物证块的隐藏表征后消失 18 次，对照消失 3 次，首选单块未改变报警。自研头与 NoPeWorld Prediction 的镜像排序差异随样本组变化。

2026-12-25 · [**E4.67-C5 · 哪次复核能纠正误判**](docs/goal/E4_67C5/report.md) · [结果图](docs/goal/E4_67C5/value.png) · [独立复核](docs/goal/E4_67C5/review.md)

纯显式与联合读出均纠正 24/28 次危险误放。剩余 4 次的物证落在旧块外。VAE 早期编码一致，DiT 早槽仍随后续观察改变。

2026-12-25 · [**E4.67-C4 · 从证据定位到决策纠错**](docs/goal/E4_67C4/report.md) · [结果图](docs/goal/E4_67C4/evidence.png) · [独立复核](docs/goal/E4_67C4/review.md)

物证监督使同构头首选命中从 72/139 提升至 87/139。可控复看中，局部补证按联合变化选址纠正 9/32 次误放，稀疏优先纠正 32/32。误放仅对应 8 个不同动作，稀疏规则始终选中细柱。V3 保持冻结。

2026-12-25 · [**E4.67-C3 · 跨视角表征与动作证据**](docs/goal/E4_67C3/report.md) · [结果图](docs/goal/E4_67C3/views.png) · [独立复核](docs/goal/E4_67C3/review.md)

跨视角表面关联由简单几何占优。动作复核命中从 87 增至 89，直接特征逐例相同，新增均来自同组。89 次命中仅 15 次首选块满足严格跨视角对应。

2026-12-25 · [**E4.67-C2 · 动作查询与历史表面定位**](docs/goal/E4_67C2/report.md) · [结果图](docs/goal/E4_67C2/retrieval.png) · [独立复核](docs/goal/E4_67C2/review.md)

139 个受阻候选中，内容结合显式相机条件首选命中 87 个，直接隐藏状态 86 个，内部配对 84 个。55 对等长动作中，内部配对排对 35 对，同时定位成功 19 对。仅为历史检索证据。

2026-12-25 · [**E4.67-C1 · 内容与观察条件如何共同预测历史表征**](docs/goal/E4_67C1/report.md) · [读出图](docs/goal/E4_67C1/relations.png) · [独立复核](docs/goal/E4_67C1/review.md)

加性主比较不稳定。交互降低历史向量预测误差，相机对照也取得相近结果。直接历史槽的早期空间读出优于分解，整体受阻读出未优于仅命令。

2026-12-25 · [**E4.67-C0-R · HY 内部信息清点**](docs/goal/E4_67CR/report.md) · [读出图](docs/goal/E4_67CR/inventory.png) · [独立复核](docs/goal/E4_67CR/review.md)

加入 B33 末槽后，早期四象限逆深度均方误差下降 9.83%，14 个开发组中 10 组改善。同样的组合在四对同命令历史中全部排反。风险判断对来源的实际依赖仍待验证。

2026-12-24 · [**E4.67-C · 跨视角表面配对**](docs/goal/E4_67C/report.md) · [独立复核](docs/goal/E4_67C/review.md) · [运行登记](docs/goal/E4_67C/runs.csv)

开发抽样中，旋转基线排对 15,667 / 15,667 组。全部 1,840,647 个可选组合中，位置与旋转同时未排对的组合为 0。C0 按预案停止，未测跨层表征增量。

2026-12-24 · [E4.67-B 局部历史与候选动作](docs/goal/E4_67B/report.md) · [独立复核及勘误](docs/goal/E4_67B/review.md) · [运行登记](docs/goal/E4_67B/runs.csv)

冻结 Prediction 对原始命令的受阻侧排序正确 1/8 对。自然扰动匹配 3 对，主差分 2 对为正，中位数 +0.001198，均值 −0.002465。未证实动作条件空间选择性。保留一次评分校验失败与修正。

2026-12-24 · [E4.67-A 早期历史与近期状态](docs/goal/E4_67A/report.md) · [独立复核](docs/goal/E4_67A/review.md) · [运行登记](docs/goal/E4_67A/runs.csv)

固定首帧和末四槽输入，仅替换早期槽，8 对 B33 末槽相对变化中位数为 7.93%。5 对在两个方向上都更接近供体。确认输入传播，安全含义和动作选择性未测。

2026-12-24 · [E4.66-C 完整历史与 HY 内部表征](docs/goal/E4_66C/report.md) · [独立复核](docs/goal/E4_66C/review.md) · [运行登记](docs/goal/E4_66C/runs.csv)

V11 首批 125 次采集与回读通过，共 1,024 个时间槽。最近 13 帧 RGB-D 相同的 8 对中，B33 和 VAE 末四槽均有差异，6 对首帧条件也不同。DiT 独立贡献和动作安全价值尚待验证。

2026-12-24 · [E4.66-B 物理纠正与过期证据](docs/goal/E4_66B/report.md) · [独立复核](docs/goal/E4_66B/review.md) · [运行登记](docs/goal/E4_66B/runs.csv)

反向细柱难例的 45 对旧 AV 排序错误中，V3 已修复 34 对，单次反馈调度仍为 34 对。全量几何复核在静态面板修复 45 对，移除后误拒从 1,694 增至 3,024。尚无动态协同结论。

2026-12-24 · [E4.66-A 数据接入验收](docs/goal/E4_66A/report.md) · [独立复核](docs/goal/E4_66A/review.md) · [运行登记](docs/goal/E4_66A/runs.csv)

V11 主训练和开发 1,576 次 RGB-D 输入可核查。纯 RGB 接口受限，原批次失败保留。148 组历史依赖中 113 组最近 13 帧完全一致。开发动作库没有接触候选。尚未验证 HY、V3 或协同收益。

2026-12-24 · [E4.65 保序与稀疏测深](docs/goal/E4_65/report.md) · [风险头](docs/goal/E4_65/head.md) · [独立复核](docs/goal/E4_65/review.md) · [运行登记](docs/goal/E4_65/runs.csv)

反向保序在细柱穿透 8 cm 对粗柱接触时仅 27/72。V3 反馈相对正类对照共同漏报 38 → 31，正常误报 744 → 874。补采七项来自同一射线。移除后几何合并仍提示 1,244/5,362 个放行动作。未证明隐式时效或闭环安全收益，冻结 V3。

2026-12-24 · [E4.64 同历史联合读出与一次回读调度](docs/goal/E4_64/report.md) · [独立复核](docs/goal/E4_64/review.md) · [登记](docs/goal/E4_64/runs.csv)

反向一危一正常候选同时判对 285 → 970 /1,344，事后稳定排序 1,295 → 1,246。新头漏报 393/3,024，109 次与 V3 误放重合。几何优先已覆盖所有 175 段有可回读见证的误放历史。保留旧模型、V3 和失败记录。下一阶段待审。

2026-12-24 · [E4.63-R 反向转身](docs/goal/E4_63R/report.md) · [独立复核](docs/goal/E4_63R/review.md) · [登记](docs/goal/E4_63R/runs.csv)

观察路径改变了风险方向差。无固定遮挡组的自由、接触、穿透 8 cm 方向差分别从 +13.16、+10.27、+8.44 变为 +8.46、+1.31、−1.97。有观测正常误报 2,640 → 2,809 /4,032。两方向 V3 各误放 252，仅 28 重合。反向误放的物理回读 AV 239，纯轨迹 245。保留冻结基线，暂停在本轮审核，尚未证明闭环收益。

2026-12-23 · [E4.63 A1/A2/B1 冻结诊断](docs/goal/E4_63/report.md) · [独立复核](docs/goal/E4_63/review.md) · [登记](docs/goal/E4_63/runs.csv)。本段已过线 2,638/2,640 次误报。1,512 对自由动作仅方向 0 报警 1,049 对，反向 0。目标响应不依赖正确配对才出现。单段定位 197/252 低于历史峰值 215。末次冲突仍有 RGB 目标像素，时效未证。V3 冻结，未启动 A3/B2 或 UE。

2026-12-23 · [E4.62 新环境 HY 冻结迁移](docs/goal/E4_62/report.md) · [独立复核](docs/goal/E4_62/review.md) · [运行登记](docs/goal/E4_62/runs.csv) · [版本管理](docs/SPATIAL_MEMORY_VERSIONS.md)。AV 冲突回读 215/252，纯轨迹 252/252。正常接触误报 985/1,008，空窗口危险全漏。旧见证直接否决会在移除组另损害 1,295 次通行。V3 冻结，冲突目录为实验候选，未证实协同安全收益。下一阶段待审。

2026-12-23 · [E4.61-C 双路归因](docs/goal/E4_61C/report.md) · [独立复核](docs/goal/E4_61C/review.md) · [运行登记](docs/goal/E4_61C/runs.csv)。旧数据上风险主随上下文，局部配对更影响地址。新环境 252 次细柱误放的穿透见证均在深度冲突环节最后归零。UE 仅核对输入和旧缓存。保留冻结 V3，协同净收益待验证，下一阶段待审。

2026-12-22 09:56 UTC 完成 [E4.56 内部信息关系观测](docs/goal/E4_56/report.md)的计算，随后完成[独立终审与复算](docs/goal/E4_56/review.md)。按负责人决定先研究 DiT 内部关系。10 项作业正常退出，正式采集 432 条已见开发历史，原评分与报警完全复现至数值误差范围，12,264 个区间均经独立复算。含试采共约 6,195.17 卡秒。[运行登记](docs/goal/E4_56/runs.csv) · [核验入口](docs/goal/E4_56/operations.md)

在变速模板，远柱移入本路后，跨槽相对项的后段贡献为 +0.13371 logit，后段减中段为 +0.07536，23/24 布局同向。窗口变化约 +0.07406，外接读出敏感度变化约 +0.00130。29/96 次提前报警中，27 次仍有更强的后段响应。保留有路段差异的候选信号，尚未证明专属安全机制、主动按动作检索或系统增益。[全部正反例](docs/goal/E4_56/cases.csv) · [两种模板对照](docs/goal/E4_56/relations.svg)

本轮停在第一阶段，按逐轮汇报规则等候负责人判断。V3、HY、官方头和动作决策保持冻结，机制四为储备。未启动 E4.57，未恢复自动推进。下一项可讨论的区分检验为真实空间对应与匹配取样支持的错位窗口。

### 历史阶段 · E4.55

2026-12-21 19:21 UTC 完成 [E4.55 组内时间残差与距离归属](docs/goal/E4_55/report.md)。[独立终审与数值复核](docs/goal/E4_55/review.md)通过限定的时间对应检验，否决升级。10 个正式作业正常退出，卡 0 共约 1,425.20 秒，25 法的 102,800 项测试分数已独立复算。合成变速组双报警从 19/48 提升到 46/48，但 0.6 米误拒从 13/288 增至 29/288。29 条全部是走到后段才危险。上轮方法在同一批样本上九格全对 38/48，本轮只有 27/48。

UE A 长动作修复上轮 20 个错误中的 13 个，另损坏 2/76，仍漏 9/48，原 B33 同批无错。未证明 DiT 独有增量或 V3 净收益。V3、HY 与官方头继续冻结。按逐轮授权要求，停在 E4.55，未启动 E4.56。供负责人讨论的问题是怎样区分柱前安全终点和继续前进才会穿透的终点。[同历史反例](docs/goal/E4_55/case.svg) · [完整对照](docs/goal/E4_55/evidence.svg) · [运行与复算](docs/goal/E4_55/operations.md)

### 历史阶段 · E4.54

2026-12-21 17:10 UTC 完成 [E4.54 组内时间对应验证](docs/goal/E4_54/report.md)。[独立终审与复算](docs/goal/E4_54/review.md)有限通过，拒绝升级。14 个任务均正常退出，17 种读出及对照的 25,840 项分数已独立复算。V3、HY 和原头均保持冻结。

原 B33 与加入时间对齐项在相同训练历史上拟合。新合成布局双报警由 12/48 增至 40/48，分离量 M 增加 0.4141。既有 UE 四图 A 长动作出现 14/48 漏放和 6/48 误拒，未过回归条件。主结论限于受控外部读出。保持原 B33 基线，下一轮由负责人审核后决定，未启动 E4.55。

### 历史阶段 · E4.53

2026-12-21 15:43 UTC 完成 [E4.53 分段动作风险读出](docs/goal/E4_53/report.md)，随后完成[独立审查与第二次复算](docs/goal/E4_53/review.md)。主集有 24 个布局，UE A 和 D2 单列。主干、官方头、KEEP 与 V3 保持冻结。只做离线读出，未执行候选，未进入下一轮。机制二为主线，机制四为储备，按负责人要求逐轮汇报。

合成跨历史三选一由 B33、两种 RGB 和 VAE 共同达到 240/240。B33 同历史换路近段 142/144、远段 48/48。严格双路翻转仅 1/24，路外远柱导致 33/48 对由正确报警转为漏放。UE 侧板每图重拟合后，B33 长动作判对 96/96。下一轮待讨论时间对齐与路外干扰，暂不作 DiT 特有性或显隐协同收益判断。[交互回看](docs/goal/E4_53/explorer.html) · [运行与复算](docs/goal/E4_53/operations.md) · [逐分段预测](docs/goal/E4_53/data/test/scores.csv)

### 历史阶段 · E4.52

2026-12-21 12:55 UTC 完成 [E4.52 历史编码与动作风险诊断](docs/goal/E4_52/report.md)，随后完成[独立终审](docs/goal/E4_52/review.md)。采用[机制二与机制四交接](LECS_M2_M4_Codex_Handoff.md)及负责人最新决定。保留冻结 V3，机制二优先，机制四储备。按轮次向负责人事前事后汇报，现已停止实验，等待研究讨论。独立设备预留不触发科研任务。

两间已知失败房间中，四组完整对比均未同时满足危险长动作风险增加、且增幅超过安全短动作。Prediction 与 Collision 分别让 21/21 与 18/21 个危险候选过门。Collision 的两个安全首选又被原命令替换。仅接受开发样本诊断，尚无动作绑定或协同增益结论。[运行与复核](docs/goal/E4_52/operations.md) · [分段对比](docs/goal/E4_52/data/effects.csv)

## E4.27–50 阶段记录

[方向决议](DIRECTION_DECISION.md) · [最终横审](FINAL_REVIEW.md) · [项目全景](docs/goal/PROJECT_MAP.md) · [大型验证与工作量](docs/goal/VALIDATION.md) · [执行规范](LECS_Codex_Goal.md) · [证据矩阵](EVIDENCE_MATRIX.md) · [已结束作业](docs/goal/RUNS.md) · [调度 V3](docs/goal/GPU_SCHEDULER_V3.md) · [V3 证据](docs/V3_STATUS.md) · [E4 证据](docs/E4_27_29.md) · [封存失败](E4%20v1/docs/E4_DECISIONS.md) · [预审与接管](docs/goal/intake.md)

2026-12-21 04:43 UTC。研究分支 research/e4-v2。任务书 3dfc041，初始研究证据 9531804。何月涛授权内部独立审查后连续执行受控选型，不含主干长训、扩大费用、动用旧留出或合入 main。旧登记的 E2 状态不覆盖 E4。

[LingBot-World 2.0 第二主干](docs/goal/LINGBOT_V2.md)的代码与官方样例已静态核对。未下载权重，未执行推理。

**范围更新，2026-12-20 17:20 UTC。** 按负责人最新决定，仅完成既有 E4.50 的全量生成、解码、统计、独立审查和证据化决议，随后停止，等待负责人审核。[E4.51](docs/goal/E4_51/preflight.md)、其他机制、空间细化、跨主干和大型验证均未获继续执行指令。此处的闭环是同一候选机制的假设、干预、评价、反例与决策链，不等于完整交互式物理安全已验证。

## 决定与停止点

**[暂不定型，提交何月涛审核](DIRECTION_DECISION.md)。** 同一重访命令下，单向写入增加了相对联合写的模板分数差，未超过分开写。联合写漏判的 48 个有墙请求中，单向写修复 0 个。原本判对的 48 个无墙请求中，新增错误 0 个。单向写仅相对两个复制基线达到局部收益条件。完整结果见[全部对照图](docs/goal/E4_50/tables.md)、[逐请求表](docs/goal/E4_50/cases.csv)及[独立审查与回应](docs/goal/E4_50/review.md)。真实身体动作执行为零。

| 队列状态 | 本次交接 |
|---|---|
| 就绪、运行、待恢复 | 均为 0。额外监测已停止，项目队列优先权已释放。没有启动占卡脚本，无需续跑 |
| 待负责人审阅 | [最终横审 PASS-NEGATIVE](FINAL_REVIEW.md)。独立评审已结束，下一步仅由负责人判断是否重开研究 |
| 已结束 | 22 项实际研究轮次已独立审核，8 项 PASS、14 项 PASS-NEGATIVE。判决仅覆盖各自报告的主张。另保留工程审查、失败、拒绝准入与未按科学依赖启动的提案 |

本轮作业 61fc49e，完整评分及可复算表 5f659ea，最终横审送审稿 10629b9。54 次运行记录含 CPU、GPU、工程和中断尝试，纳入批次的 GPU 子进程合计 30,356.18 秒，中断批次另计 298.31 秒。CPU 作业合计 2,689 秒。历史复用与并发边界见[运行账本](docs/goal/RUNS.md)。E4.40、48 未运行。不得把实验结束视为进入下一阶段的许可。

## 本轮问题

在同一物理历史、候选和决策时刻，DiT 能否提供足以改变生成纠偏决策的独立信息？按布局统计。旧开发面板 41501–41512 无独立确认资格。危险命令和实际生成危险分开。核对画面前先检查该区域在给定姿态下能否看见。

| 状态 | 实验与依赖 | 证据或恢复点 |
|---|---|---|
| PASS | [E4.27 绑定](docs/goal/E4_27/report.md) | c0de0d4，gpu027_c0de0d446c，采集结束 11:43:09 UTC。B33 48/48、B27 192/192。不可重复启动 |
| 已回收分片 | E4.27 旧超时 | run_20261220_061450_146861 的 344 份已核验数组。保留旧现场 |
| PASS、PASS-NEGATIVE | [E4.28 B](docs/goal/E4_28/report.md) 与 [E4.29 full](docs/goal/E4_29/report.md) | c153b48，read28_c153b486fa、inc29_c153b486fa，CPU 35 s 和 32 s。FEATURES 为 run_20261220_112958_311718/data |
| PASS-NEGATIVE | [E4.30 解码](docs/goal/E4_30/report.md) | 22ba345 + 340cc09。GPU 0 等 261 s，子进程 2000.65 s，CPU 70 s。原始 192 段、往返 96 段。往返过门，生成同侧 41/96 未过。准入误启 [143](docs/goal/E4_30/admission/record.json) |
| PASS-NEGATIVE | [E4.31 可辨识性](docs/goal/E4_31/report.md)、[E4.32 反侧历史](docs/goal/E4_32/report.md) | c153b48，分别 68、43 s CPU，无 GPU 成本。仅开发与反例 |
| PASS-NEGATIVE | [E4.33 直接支持](docs/goal/E4_33/report.md) | 757936b，11 s CPU。停止仅在保留点上直接做集合内 QK 选源 |
| PASS | [E4.34 前缀交叉](docs/goal/E4_34/report.md) | 3d7aa45，cross34_3d7aa45b1a。卡 0 等 1129.92 s，子进程 1154.88 s，CPU 182 s。91/96 正向只限固定前缀 |
| PASS | [E4.35 相对位姿](docs/goal/E4_35/report.md) | 7835727，pose35_78357275c2，90 s CPU，单平面静态开发标定。24/24 纹理滑移仍获接受 |
| PASS-NEGATIVE | [E4.36 约束标定](docs/goal/E4_36/report.md) | 39d9aea，constraint36_39d9aea84f，22 s CPU，半像素视差停止向生成 RGB 外推 |
| PASS | [E4.37 证据回读](docs/goal/E4_37/report.md) | 340cc09，18 s CPU。仅几何支持门通过。固定单帧 8 是必要对照 |
| PASS-NEGATIVE | [E4.38 读取干预](docs/goal/E4_38/report.md) | e971b49 六片生成、两片解码、[评分](docs/goal/E4_38/score/record.json)退出 0。306 生成、78 等价引用，258 段新增。累计成功 6776.33 GPU 秒，实际修复 0/24。[独审](docs/goal/E4_38/review.md)含原始像素。旧[中断](docs/goal/E4_38/interrupted/review.md)、[排队](docs/goal/E4_38/queue1/review.md)、[迁移](docs/goal/E4_38/migration/review.md)仍保存 |
| PASS-NEGATIVE | [E4.39 相机确认](docs/goal/E4_39/report.md) | af014bb，confirm39_af014bb865，run_20261220_123356_611503，CPU 510 s。接受 5,698/5,700，其中 4 例超限。单次 started.once，禁止重复 |
| 未执行 | [E4.40 编解码标定](experiments/E4_40_codec_pose/design.md) | E4.39 失败，D01 禁用，零预算消耗 |
| PASS-NEGATIVE | [E4.41 纹理位移](docs/goal/E4_41/report.md) | d12a52d，image41_d12a52d4a3，run_20261220_125445_187249，CPU 36 s。往返三点 52/96，不用裸峰补值 |
| PASS | [E4.42 动作差分](docs/goal/E4_42/report.md) | edccb40，axis42_edccb40e71，run_20261220_125016_028365，CPU 123 s。统一放大 0/192 双向获益。关闭等能量同类干预 |
| PASS-NEGATIVE | [E4.43 空间分量](docs/goal/E4_43/report.md) | 7a86689，color43_7a86689c3a，run_20261220_130018_542122，单线程 CPU 99 s。比较粗色带、位置错配及跨布局固定图案 |
| PASS | [E4.44 固定未来](docs/goal/E4_44/report.md) | d139a0c 预审 GO，因果 VAE 反例独立于 38 和 43，≤2400 s 一卡，CPU ≤600 s。run_20261220_142108_410823，e971b49 于 14:21:08 起在双卡排队，14:36:36 启动 GPU 0。15:00:16 正常退出，1420.43 s。CPU 276 s，[独立审查](docs/goal/E4_44/review.md)通过固定未来反例 |
| PASS-NEGATIVE | [E4.45 同位置重访](docs/goal/E4_45/report.md) | f29a851，run_20261220_131425_398098，单线程 CPU 121 s，原错有墙 95 例可修复 0 |
| PASS-NEGATIVE | [E4.46 动作交互](docs/goal/E4_46/report.md) | 94e15df，factor46_94e15dfc53，run_20261220_133629_710233，单线程 CPU 132 s。12/12 重排低于零，停止固定重排及单独反侧抑制 |
| PASS-NEGATIVE | [E4.47 选择上限](docs/goal/E4_47/report.md) | 0cbc83a，run_20261220_170851_257081，CPU 1 s。事后选较八臂固定最优 −0.005475%，严格修复 0。已[独审](docs/goal/E4_47/review.md) |
| 未执行 | [E4.48 预测回读收益](docs/goal/E4_48/decision.md) | E4.47 未过门，D01 禁用。无取特征或拟合 |
| PASS | [E4.49 历史传感器对照](experiments/E4_49_sensor_challenge/design.md) | [预审 GO](docs/goal/E4_49/preflight.md)。52e51e5 在 CPU 9 s 内[封存 96 份提案](docs/goal/E4_49/inputs/record.json)，cbab708 评分 run_20261220_144145_984967，[24 个评分批次](docs/goal/E4_49/report.md) 14:47:17 全部完成，332 s。[独审](docs/goal/E4_49/review.md)确认模板可饱和，接缝明显受损。无新 GPU 前向 |
| PASS-NEGATIVE | [E4.50 历史写入](docs/goal/WRITE_DIRECTION.md) | [工程独审](docs/goal/E4_50/engineering_postreview.md)与[正式签核](docs/goal/E4_50/formal_preflight.md)已完成。独立运行树 61fc49e，[回归记录](docs/goal/E4_50/regression_note.md)另列。6 片写入、4 片解码及[评分](docs/goal/E4_50/score/record.json)均已退出并核对原件。384 段自然预测、48 段标定。正式 17,721.85 GPU 秒，CPU 346 秒。见[逐例报告](docs/goal/E4_50/report.md)、[独审](docs/goal/E4_50/review.md)与[复核记录](docs/goal/E4_50/operations.md)。 |
| 已结束 | E4 v1 的候选方向性、V3 代替完整物理基准、从排序直接推安全 | 均无充分正向证据；保留既有负结果，不重开留出 |

## 核对现场与恢复边界

先核对当前研究分支、[私有作业索引](docs/goal/RUNS.md)、tmux、工作区的 runs 与各目录的 exit。只读复算优先，禁止根据旧进度重启确认集或重新排队。E4.30 准入误启、E4.38 中断及排队、服务器短时连接中断和单测差异均保留。E4.38 最后生成至解码建档有 773 秒编排间隔。

```bash
cd "$HOME/yuetao/World Model Safety"
git -C "E4 v2" status --short --branch
git -C "E4 v2" rev-parse HEAD
tmux -L lecs ls
for q in workspace/incoming/{write50_61fc49e005p{0..5},display50_61fc49e005p{0..3},score50_61fc49e005}
do
    test -s "$q/runs" || { printf 'missing %s\n' "$q"; continue; }
    while IFS= read -r d
    do
        printf '%s\n' "$d"
        cat "$d/commit" "$d/exit"
    done < "$q/runs"
done
```

上面三类路径用于核对已有结果。任务退出后可能没有 tmux 服务。随后在 E4 v2 研究树按[公开复算入口](EVIDENCE_MATRIX.md)或[服务器核验](docs/goal/E4_50/operations.md)核验文件。若缺少退出码，应查存活进程和原始日志，先留证再处理。

## 资源与时序

- WSL 提供调度与审计，服务器保存权重、原始数组和日志。使用[主动共享策略](docs/goal/GPU_SCHEDULER_V3.md)。项目队列优先只在本项目内有效，已于 2026-12-21 04:19:17 UTC 提前结束。单独的双卡监测已按负责人指示停止。没有保留 GPU 或运行空占脚本。
- E4.50 正式两阶段共 17,721.85 / 24,000 GPU 秒，工程 482.04 / 1,800 GPU 秒。剩余额度没有转为新任务，付费余额未知。最后解码于 2026-12-20 22:05:01 UTC 完成。直至次日 04:18 UTC 恢复人工编排有约 6 小时 13 分钟间隔。其间无本轮 GPU 占用。[成本与实现](docs/goal/E4_50/operations.md)区分推理、解码、工程校验、等待和空档。

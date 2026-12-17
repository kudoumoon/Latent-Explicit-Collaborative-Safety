<div align="center">

# LECS · Latent-Explicit Collaborative Safety

**交互式视频世界模型中的空间记忆与动作安全**

[English](README.en.md)　·　[研究总览](docs/RESEARCH_OVERVIEW.md)　·　[实验索引](docs/EVIDENCE.md)　·　[逐例查看][viewer]　·　[复现指南](docs/REPRODUCE.md)

<img src="docs/figures/lecs/concept.png" width="100%" alt="概念图。相机看向右侧，身后的橙色隔断已经离开当前视野。"/>

<sub>概念示意　·　青色为当前视野，橙色为先前见过的障碍。点线表示一条可能穿过隔断的候选路径。</sub>

</div>

## 转身之后，还记得身后的墙吗？

只看眼前的画面，身后有墙和身后有开口可能完全一样。对准备后退的人，两种情形却需要不同判断。LECS 研究如何在动作发生前，从有限的观察历史中找出与整条运动轨迹有关的证据，同时允许绕行和正常接触。

[E4.25 · 两个动作先核验哪一个？](outputs/E4_25_pairs/run_20261217_141102_965803/report.md)　筛选后的 307 个斜前动作对全部两侧自由。保留每列四点的显式对照，停止本组 DiT 排序。

[E4.24 · 身体已经走过的地方能补证吗？](outputs/E4_24_body/run_20261217_140339_214628/report.md)　假设既往无穿透，连续轨迹能让 30 条自由未决请求有条件通过，49 个离散位置已覆盖其中 28 条。

[E4.23 · 一次转头能补齐证据吗？](outputs/E4_23_view/run_20261217_134450_360826/report.md)　2,616 条自由未决中，八向仅 3 条可能补齐。模拟深度复测后新增放行 0 条。

[E4.21 · 离视行人会改变选路吗？](outputs/E4_21_lyon/run_20261217_132344_644110/report.md)　九处场所的 52 对候选仅有 1.81 厘米的中位位置容差，停止在这批记录上评估隐式增益。

[E4.20 · 猜不出箱子会不会停，还能选对动作吗？](outputs/E4_20_decision/run_20261217_130959_980371/report.md)　运动外推避开 48 次穿透，另有 48 个空场请求未决。[动态数据准入](docs/E4_DYNAMIC_DATA.md)

[E4.18 · 四步生成与末步干预](outputs/E4_18_denoise/run_20261217_122405_752599/report.md)　匹配动作在终态仅 6/12 个房间更强，固定末步输入后仅 4/12。[何时值得逐动作读取？](docs/E4_ACTION_READOUT.md)

[E4.17 · 44 个场景的轨迹复核](outputs/E4_17_trajectory/run_20261217_121556_882776/report.md)　111 次穿透中 28 次仅历史有直接证据。V1 对 2,623 条自由路径仅放行 7 条。

[E4.15 · GPU 重访检验](outputs/E4_15_revisit/run_20261217_114216_342296/report.md)　只有 5/12 个房间在走向旧墙时表现出更强的正确方向更新。[如何检验隐式增益](docs/E4_VALUE.md)

[E4.16 · 同路不同到达时刻](outputs/E4_16_timing/run_20261217_115238_308559/report.md)　外推找回 48 次穿透，突然停车时又误警 48 次。

[E4.14 · 布面与车长](outputs/E4_14_material/run_20261217_113541_488289/report.md)　粗频谱找回主组 96/96 次穿透，盲组仍漏 96/96。

**[E4 阶段判断](docs/E4_DECISIONS.md)**　较早的历史能影响真实 DiT 的中层响应。固定动作码和终点后，[向旧墙探得更远](outputs/E4_11_return/run_20261217_104953_388160/report.md)时，12 个布局的末片平均响应差全部变小。该方向与预期相反。相对廉价显式记忆的安全增益仍待验证。

<details>
<summary>展开 E4 开发实验、反例与对照</summary>

[E4.13 · 遮挡后两车换位](outputs/E4_13_association/run_20261217_105608_246411/report.md)　货物摆放不同时，两帧深度判对 192/192。货物相同且全程不可区分时，匹配方法全部未决，含 96 次穿透。

[E4.10 · 离视历史的时间位置](outputs/E4_10_temporal/run_20261217_102556_652516/report.md)　同时替换末段潜码与历史键值，12/12 个布局的中层双侧平均差仍为正。第 53 块仅 4/12 为正。

[E4.12 · 碰撞端离视](outputs/E4_12_extent/run_20261217_104253_890742/report.md)　任何固定单帧至多判对 288/384 条主提案，首尾两帧深度判对 384/384。连续量在 24 次正常接触中误报警 11 次。

[E4.09 · 旧空闲证据失效](outputs/E4_09_recheck/run_20261217_102301_284317/report.md)　480 个历史格心中 168 个后来被占用。首帧位置暴露了运动类型，在两种不可区分的盲分叉中联合定位为 0/48。

[E4.07 · 历史缓存的路径干预](outputs/E4_07_paths/run_20261217_095402_427847/report.md)　将相机分支的侧墙历史替换为无墙历史后，中层同侧响应差在 12/12 个布局仍为正。当前相机计算始终保留。

[E4.08 · 单帧检索](outputs/E4_08_retrieval/run_20261217_100521_740564/report.md)　每列四点的显式索引找到 163/178 次穿透，与全帧点证据一致。仍有 2 次误放和 13 次穿透未决。

[E4.04 · 距离干预](outputs/E4_04_range/run_20261217_092705_699226/report.md)　·　[E4.06 · 单次动作间隙](outputs/E4_06_margin/run_20261217_095103_512760/report.md)　·　[跨机复核](outputs/E4_05_portability/run_20261217_095220_768549/report.md)

12 个布局的中层响应差随横移端点变化，未通过穿透边界检验。加入第 27 块查询后，同侧间隙误差从 93.71 变为 94.82 毫米。

[E4.05 · 回读原始深度](outputs/E4_05_witness/run_20261217_093722_137480/report.md)　从 V3 指向的一帧中找回 8/8 次漏放的穿透证据，涉及 4 个终点。仍有 22/48 次接触未被正确识别。

[位姿与动作码交叉干预](outputs/E4_02_movement/run_20261217_090544_991605/report.md)　·　[离视自旋反例](outputs/E4_03_spin/run_20261217_091553_870624/report.md)

第 27、33 层的同侧响应随动作码交换而反转，最终输出未通过相同判据。另一组理想仿真中，深度相同的球可以有相反自旋，定制的双帧 RGB-D 估计器已解决全部 96 个候选，DiT 增量仍待验证。

**[E4.02 · 离视历史与动作条件](outputs/E4_02_history/run_20261217_084948_071640/report.md)**　12 组房间，DiT 第 27 层写入和 12 字节 RGB 色差均分对 36/36。候选查询仍会漏警，尚无隐式独有增益证据。

**[E4.01 · 真实 DiT 只读接入](outputs/E4_01_dit/run_20261217_075947_674762/report.md)**　已从 HY-WorldPlay 的 54 个块中选取 6 层，分别读取历史写入和候选查询状态。单条回放显示查询对历史错序敏感，安全语义仍待验证。

我们已在受控仿真里比较空间记录的写入、保留和读取方式。DiT 隐藏状态能否补充几何证据，仍是开放问题。V1 是工程基线，V3 是待审的研究方案。

</details>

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

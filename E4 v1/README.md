# E4 v1 · 已封存的探索实验

[返回项目](../README.md) · [E4 v2 设计](../docs/E4_V2.md) · [V3 核验](../docs/V3_STATUS.md) · [历史判断](docs/E4_DECISIONS.md) · [后续证据要求](docs/E4_NEXT_EVIDENCE.md)

这一版研究了历史能否读出、哪些缓存携带差异、动作是否改变响应以及哪些几何问题仍有歧义。保留 E4.01 至 E4.26 共 30 个实验目录、34 个公开运行目录、32 份逐次报告与 55 份测试脚本。E4.19 和 E4.22 从并行研究分支补入。各条回放的原始数组、日志与私有输入留在服务器。

## 先看这四组

- **可读出**。E4.02 在受控场景可分辨离视历史。仅分辨左右，无法说明模型主动使用。
- **可干预**。E4.07、E4.10 和 E4.22 逐步缩小了在特定测试中仍能保留响应的历史通路。无法据此裁剪生产缓存。
- **反例**。E4.11、E4.15 和 E4.18 不支持把原生响应强度当作运动风险。E4.19 区分身体扫掠与画面重现。
- **尚无判决**。E4.26 在 2026-12-17 14:42:22 UTC 完成 168 次写入、336 次查询和 28 次逆序核对。采集退出码为零，尚未进行预定计分与结果审查。两条候选都自由，不能拿来验证安全收益。

## 完整目录

退出码描述运行过程。负结论也可能来自成功运行。E4.12 同时保留采集失败与后续计分状态。保留 E4.01、E4.05、E4.10、E4.23 的失败记录。

| 编号 | 代码 | 报告或数据 | 运行目录与退出码 |
|---|---|---|---|
| E4.01 | [bridge](experiments/E4_01_bridge/) | WSL 接入前设计，未附实验结果 | — |
| E4.01 | [dit](experiments/E4_01_dit/) | [E4.01 · 首轮写盘失败](outputs/E4_01_dit/run_20261217_075246_230496/report.md) | [`run=1`](outputs/E4_01_dit/run_20261217_075246_230496/) |
| E4.01 | [dit](experiments/E4_01_dit/) | [E4.01　同一条前进提案，交换两段历史会改变 DiT 的响应吗？](outputs/E4_01_dit/run_20261217_075947_674762/report.md) | [`run=0`](outputs/E4_01_dit/run_20261217_075947_674762/) |
| E4.02 | [history](experiments/E4_02_history/) | [E4.02 · 看过的墙离开视野后，DiT 里还剩什么？](outputs/E4_02_history/run_20261217_084948_071640/report.md) | [`cpu=0, gpu=0, limits=0, score=0`](outputs/E4_02_history/run_20261217_084948_071640/) |
| E4.02 | [limits](experiments/E4_02_limits/) | [合并在 E4.02 的边界分析](outputs/E4_02_history/run_20261217_084948_071640/limits.json) | — |
| E4.02 | [movement](experiments/E4_02_movement/) | [E4.02-D03 · 左移时对左墙更敏感，跟着相机走还是跟着动作码走？](outputs/E4_02_movement/run_20261217_090544_991605/report.md) | [`run=0, gpu=0, score=0`](outputs/E4_02_movement/run_20261217_090544_991605/) |
| E4.03 | [spin](experiments/E4_03_spin/) | [E4.03 · 球已经离开视野，知道它刚才怎样旋转有用吗？](outputs/E4_03_spin/run_20261217_091553_870624/report.md) | [`run=0`](outputs/E4_03_spin/run_20261217_091553_870624/) |
| E4.04 | [range](experiments/E4_04_range/) | [E4.04 · 移动距离会改变离视响应，穿透时是否特别明显？](outputs/E4_04_range/run_20261217_092705_699226/report.md) | [`run=0, score=0`](outputs/E4_04_range/run_20261217_092705_699226/) |
| E4.05 | [portability](experiments/E4_05_portability/) | [跨机复核数据](outputs/E4_05_portability/run_20261217_095146_018450/) | [`run=0`](outputs/E4_05_portability/run_20261217_095146_018450/) |
| E4.05 | [portability](experiments/E4_05_portability/) | [E4.05-D02 · 相同深度观察为何跨机校验失败？](outputs/E4_05_portability/run_20261217_095220_768549/report.md) | [`run=0`](outputs/E4_05_portability/run_20261217_095220_768549/) |
| E4.05 | [witness](experiments/E4_05_witness/) | [E4.05-D01 · 服务器初次校验失败](outputs/E4_05_witness/run_20261217_093629_550741/report.md) | [`run=1`](outputs/E4_05_witness/run_20261217_093629_550741/) |
| E4.05 | [witness](experiments/E4_05_witness/) | [E4.05 · 漏掉栏杆，是没看见，还是没有保留关键点？](outputs/E4_05_witness/run_20261217_093722_137480/report.md) | [`run=0`](outputs/E4_05_witness/run_20261217_093722_137480/) |
| E4.06 | [margin](experiments/E4_06_margin/) | [E4.06 · 只给一个候选动作，DiT 能算准身体离墙多远吗？](outputs/E4_06_margin/run_20261217_095103_512760/report.md) | [`score=0`](outputs/E4_06_margin/run_20261217_095103_512760/) |
| E4.07 | [paths](experiments/E4_07_paths/) | [E4.07 · 模型通过哪一路历史缓存对离视墙作出方向响应？](outputs/E4_07_paths/run_20261217_095402_427847/report.md) | [`run=0, score=0`](outputs/E4_07_paths/run_20261217_095402_427847/) |
| E4.08 | [retrieval](experiments/E4_08_retrieval/) | [E4.08 · 动作改变后，选对历史帧能阻止多少次误放？](outputs/E4_08_retrieval/run_20261217_100521_740564/report.md) | [`score=0`](outputs/E4_08_retrieval/run_20261217_100521_740564/) |
| E4.09 | [recheck](experiments/E4_09_recheck/) | [E4.09 · 旧的空闲记录什么时候会误导这一次动作？](outputs/E4_09_recheck/run_20261217_102301_284317/report.md) | [`score=0`](outputs/E4_09_recheck/run_20261217_102301_284317/) |
| E4.10 | [temporal](experiments/E4_10_temporal/) | [E4.10-D01 · 首次模型加载检查失败](outputs/E4_10_temporal/run_20261217_101823_732485/report.md) | [`run=1`](outputs/E4_10_temporal/run_20261217_101823_732485/) |
| E4.10 | [temporal](experiments/E4_10_temporal/) | [E4.10 · 同时换掉末位置的输入与缓存，模型对旧墙的响应还在吗？](outputs/E4_10_temporal/run_20261217_102556_652516/report.md) | [`run=0, score=0`](outputs/E4_10_temporal/run_20261217_102556_652516/) |
| E4.11 | [return](experiments/E4_11_return/) | [E4.11 · 走得更靠近旧墙，回到原点时模型响应更大吗？](outputs/E4_11_return/run_20261217_104953_388160/report.md) | [`run=0, score=0`](outputs/E4_11_return/run_20261217_104953_388160/) |
| E4.12 | [extent](experiments/E4_12_extent/) | [E4.12 · 碰撞端离视，另一端仍在画面中](outputs/E4_12_extent/run_20261217_104253_890742/report.md) | [`acquisition=1, score=0`](outputs/E4_12_extent/run_20261217_104253_890742/) |
| E4.13 | [association](experiments/E4_13_association/) | [E4.13 · 遮挡之后，应该把车长配给哪辆车？](outputs/E4_13_association/run_20261217_105608_246411/report.md) | [`score=0`](outputs/E4_13_association/run_20261217_105608_246411/) |
| E4.14 | [material](experiments/E4_14_material/) | [E4.14 · 重新出现的布面属于哪辆车？](outputs/E4_14_material/run_20261217_113541_488289/report.md) | [`score=0`](outputs/E4_14_material/run_20261217_113541_488289/) |
| E4.15 | [revisit](experiments/E4_15_revisit/) | [E4.15 · 朝旧墙重访，预测会更接近正确的变化吗？](outputs/E4_15_revisit/run_20261217_114216_342296/report.md) | [`cpu=0, gpu=0, score=0`](outputs/E4_15_revisit/run_20261217_114216_342296/) |
| E4.16 | [timing](experiments/E4_16_timing/) | [E4.16 · 一条空闲记录能管到身体到达的那一刻吗？](outputs/E4_16_timing/run_20261217_115238_308559/report.md) | [`score=0`](outputs/E4_16_timing/run_20261217_115238_308559/) |
| E4.17 | [trajectory](experiments/E4_17_trajectory/) | [E4.17 · 走过 44 个场景，哪些危险只在历史中看得见？](outputs/E4_17_trajectory/run_20261217_121556_882776/report.md) | [`cpu=0, gpu=0, score=0`](outputs/E4_17_trajectory/run_20261217_121556_882776/) |
| E4.18 | [denoise](experiments/E4_18_denoise/) | [E4.18 · 四步走完，旧墙的影响会随动作选对方向吗？](outputs/E4_18_denoise/run_20261217_122405_752599/report.md) | [`gpu=0, score=0`](outputs/E4_18_denoise/run_20261217_122405_752599/) |
| E4.19 | [frustum](experiments/E4_19_frustum/) | [E4.19 · 身体会撞到，测点却不会再次入镜](outputs/E4_19_frustum/run_20261217_123323_730057/report.md) | [`run=0`](outputs/E4_19_frustum/run_20261217_123323_730057/) |
| E4.20 | [decision](experiments/E4_20_decision/) | [E4.20 · 猜不出箱子会不会停，还能选对动作吗？](outputs/E4_20_decision/run_20261217_130959_980371/report.md) | [`run=0`](outputs/E4_20_decision/run_20261217_130959_980371/) |
| E4.21 | [lyon](experiments/E4_21_lyon/) | [E4.21 · 看不见的行人会改变哪条路能走吗？](outputs/E4_21_lyon/run_20261217_132344_644110/report.md) | [`run=0`](outputs/E4_21_lyon/run_20261217_132344_644110/) |
| E4.22 | [keys](experiments/E4_22_keys/) | [E4.22 · 旧墙离开画面后，哪部分历史还能随动作改变响应？](outputs/E4_22_keys/run_20261217_133304_516258/report.md) | [`gpu=0, score=0`](outputs/E4_22_keys/run_20261217_133304_516258/) |
| E4.23 | [view](experiments/E4_23_view/) | [E4.23 · 转一次头能让多少条未决路径有机会获准？](outputs/E4_23_view/run_20261217_134450_360826/report.md) | [`run=0`](outputs/E4_23_view/run_20261217_134450_360826/) |
| E4.23 | [view](experiments/E4_23_view/) | [E4.23-D02 · 首次启动失败](outputs/E4_23_view/run_20261217_134845_046506/report.md) | [`run=1`](outputs/E4_23_view/run_20261217_134845_046506/) |
| E4.23 | [view](experiments/E4_23_view/) | [E4.23-D02 · 八个视角都试过，还能补回几条可走路径？](outputs/E4_23_view/run_20261217_134904_552975/report.md) | [`run=0`](outputs/E4_23_view/run_20261217_134904_552975/) |
| E4.24 | [body](experiments/E4_24_body/) | [E4.24 · 走过的空间能帮多少次？](outputs/E4_24_body/run_20261217_140339_214628/report.md) | [`run=0`](outputs/E4_24_body/run_20261217_140339_214628/) |
| E4.25 | [pairs](experiments/E4_25_pairs/) | [E4.25 · 同样向前，只能先查一边，DiT 还有多少纠错机会？](outputs/E4_25_pairs/run_20261217_141102_965803/report.md) | [`run=0`](outputs/E4_25_pairs/run_20261217_141102_965803/) |
| E4.26 | [remap](experiments/E4_26_remap/) | [GPU 采集，未计分](outputs/E4_26_remap/run_20261217_142207_151261/events.jsonl) · [几何记录](outputs/E4_26_remap/run_20261217_142207_151261/geometry.jsonl) | [`run=0`](outputs/E4_26_remap/run_20261217_142207_151261/) |

## 复核与迁移

[归档前快照](https://github.com/kudoumoon/Latent-Explicit-Collaborative-Safety/tree/9f051c407708e630be3749f90eb776acccb8bf5a)保留旧目录布局，包含合流时补入的两项并行研究和 E4.26 采集记录。归档仅移动文件，原实验脚本和报告保留原文。链回 E2 的页面及研究方案链接只用于导航。复核归档字节、运行全部回归时，在仓库根目录执行以下命令。

```bash
set -e
(cd "E4 v1" && sha256sum -c --quiet archive.sha256)
PYTHONPATH=src python -m unittest discover -s tests -v
```

历史脚本有相对路径、私有输入、提交号及工作目录约束。重建某次实验时应在隔离工作树检出该次采集或计分提交，按原报告准备输入。仓库首页仅保留总入口。归档不授权重跑、恢复留出或重新赋予旧结论。

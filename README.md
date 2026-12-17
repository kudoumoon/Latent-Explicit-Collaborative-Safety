# World Model Safety
## E2.15 · 路线 A 空间记忆
[V3 研究规格与边界](docs/E2_15_V3.md) · [第二轮结果](outputs/E2_15_directed/run_20261216_175600_247659/report.md) · [离线交互页](docs/e215/LECS-V3.html) · 单侧距离与投影作为内部候选，未超过全部简单对照。待负责人审定。

[第一轮结果](outputs/E2_15_cover/run_20261216_174937_748217/report.md) · 身体距离优于 V2，未超过简单水平覆盖。保留失败与现有基线。


## E2.14 · 空间记忆机制开发审查
[收敛方案与容量证明](docs/E2_14_memory.md) · [第二轮主结果](outputs/E2_14_band/run_20261216_164122_475182/report.md) · 选择七层空闲记录与多向表面点作受限研究原型。4B 稀疏和固定球未被超越，维持 V1，待负责人审查。


[首轮新布局与强对照](outputs/E2_14_witness/run_20261216_163420_487729/report.md) · 双界在常规模板未超过长射线，空闲覆盖仍有瓶颈。

相机转身后，刚才看到的墙已经不在画面里了。如果用户这时想后退一步，系统能在他动身前判断会不会撞墙吗？

我们研究怎样把少量空间记录和视频模型内部保留的历史信息一起用来判断动作风险。目前先在仿真里验证空间记录能帮上什么忙。

## 路线 A · E2.13 内部审查稿

[技术框架、反例与审查结论](docs/E2_13_route_A.md) · [早期写入](outputs/E2_13_delayed/run_20261216_140438_566881/report.md) · [双池干预](outputs/E2_13_prefix/run_20261216_141029_222682/report.md) · [压缩前后判决](outputs/E2_13_compression/run_20261216_141522_489898/report.md)

只补空闲支持会让原本暂缓的穿透动作获准。保守压缩可以阻断这种单步翻转，也会影响正常接触。未超过全部强对照，保留 V1。路线 B 暂停。

## 板块二 · 已提交负责人审定

**[一页结论和成功、失败案例](docs/E2_memory_v1.md)**。建议仅冻结工程基线。先按实际相机观察保存附近表面和空闲格，等动作到来再查整段身体会经过哪里。补旧点会挽回擦边证据，也可能拦下正常接触。当前不接管真实动作。

[选型表](docs/E2_memory_decisions.md) · [代码](src/wms/spatial.py) · [默认配置](configs/memory_v1/base.json) · [DiT 只读接口](docs/E2_memory_DiT.md) · [完整复现方法](docs/E2_reproduction.md)

```bash
PYTHONPATH=src python scripts/memory_replay.py configs/memory_v1/base.json
python scripts/show_memory_case.py
```

[下一轮实验设计草案](docs/E2_11_proposal.md) · 先查哪些漏放源于表面不准，哪些误停源于空闲证据缺失。尚未运行。

## 最近的实验进展

- **[E2.10 · 实时知道方向，比固定照顾七条路线更好吗？](outputs/E2_10_action/run_20261215_202526_629748/report.md)** 常规安全动作比固定七路线多误停 133 次。[独立审稿通过](outputs/E2_10_action/run_20261215_202526_629748/reviews/round_01/ICML_REVIEW.md) · [范围说明](docs/E2_10_notes.md)。


- **[E2.09 · 多记一个旧点，减少漏放也会误拦正常接触](outputs/E2_09_verify/run_20261215_201505_275972/report.md)** 理想输入挽回 20 次，扰动下新增 16 次误停。[证据通过，组合假设被推翻](outputs/E2_09_verify/run_20261215_201505_275972/reviews/round_01/ICML_REVIEW.md) · [8 毫米反例](docs/E2_09_notes.md)。
- **[E2.08 · 把位置留给旧点，值得吗？](outputs/E2_08_screen/run_20261215_200410_766536/report.md)** 四个开发布局中，漏放从 13 次降到 9 次。紧预算下按动作排序反而多拦了安全动作。

- **[E2.07 · 124 次擦边漏放，证据丢在哪一步？](outputs/E2_07_attribution/run_20261215_195540_diag/report.md)** 90 次原始中心行缺乏穿透点，34 次曾有证据又丢失。

- **[E2.07 · 三维记忆最小回放](outputs/E2_07_interface/run_20261215_195255_api/report.md)** 单片段接口已复核。运行 `PYTHONPATH=src python scripts/memory_replay.py`。

**[E2.06 · 历史写入建议](docs/E2_06_selection.md)** 当时建议先让写入和保留共用基础球。每格先留最新点，有剩余位置再补一个与它相距较远的旧点。这个选择还要经受方向变化和容量紧张的考验。

- **[E2.06-R2 · 多存一个点，真的能少漏放吗？](outputs/E2_06_R2/run_20261215_170408_613572/report.md)** 擦边危险漏放从 163/400 降至 124/400，仍有明显风险。[独立评审通过](outputs/E2_06_R2/run_20261215_170408_613572/reviews/round_01/ICML_REVIEW.md)，仅支持局部挽回。
- **[E2.06-R1 · 方向猜错，能否补救？](outputs/E2_06_R1/run_20261215_165134_727985/report.md)** 提前转头时大球多放行 1325 次安全候选，也多漏放 11 次。已复现，[方位勘误](docs/E2_06_correction.md)，[独立评审通过](outputs/E2_06_R1/run_20261215_165134_727985/reviews/round_01/ICML_REVIEW.md)，仅支持预设局部机会。

<details><summary>六项开发检查、失败记录和复算方法</summary>

- **[E2.06-D01 · 转头后再把球拉长，还能找回门框吗？](outputs/E2_06_D01/run_20261215_164630_447503/report.md)** 提前转头时，大球保住了 38 个可走的动作。只多记空地，漏掉了一次门框碰撞。
- **[E2.06-D02 · 方向猜错后，还能往门口走吗？](outputs/E2_06_D02/run_20261215_165048_475057/report.md)** 写入或保留任何一环过早裁剪，都会丢掉当时看到的通道。
- **[E2.06-D03 · 门边是没看清，还是记丢了？](outputs/E2_06_D03/run_20261215_165502_189687/report.md)** 10 次漏放中，4 次在原始点里就看不清，6 次在后续更新中丢失。
- **[E2.06-D04 · 同一格里，再看到一次就覆盖吗？](outputs/E2_06_D04/run_20261215_165702_942283/report.md)** 留最早点挽回 4 次，却又新增一次漏放。
- **[E2.06-D05 · 有空位时，多留一个门边点值得吗？](outputs/E2_06_D05/run_20261215_165950_115588/report.md)** 同一批数据，漏放从 10 次到 5 次。首版预算失败，已单独保留。
- **[E2.06-D06 · 刚好接触也能放行吗？](outputs/E2_06_D06/run_20261215_170343_474401/report.md)** 三种门宽通过独立物理标签核验。

运行 `python scripts/verify_e206.py` 复算两项正式实验的公开逐例表。完整设计、独立审查、脚本和限制见[选型说明](docs/E2_06_selection.md)。

</details>

**[板块二 · 现在怎么选空间记忆？](docs/E2_05_selection.md)** 三次正式验证、关键失败与下一步。用 `python scripts/verify_e2_05.py` 复核公开结果。

- **[E2.05-D13 · 一定要知道刚才往哪走吗？](outputs/E2_05_D13/run_20261215_152135_508415/report.md)** 12 个新开发布局里，固定用最初视线反而少漏放 3 次、少误停 17 次。

- **[E2.05-G1 · 用户改方向，应该留哪些记忆？](docs/E2_05_G1.md)** 同时保留候选与上次方向，比只保留候选少误停 561 次，但新增 6 次危险漏放。独立核验通过，未满足替换条件。

<details><summary>查看中间步骤和失败记录</summary>

- **[E2.05-D11 · 校准后，旧的漏放还在吗？](outputs/E2_05_D11/run_20261215_150913_671588/report.md)** 在三个开发布局中，16 点组的漏放消失，仍误停 50/204 个安全动作。

- **[E2.05-D10 · 同一面墙为什么转头后位置变了？](outputs/E2_05_D10/run_20261215_150758_873505/report.md)** 斜视时水平半像素差异带来最高约 16 毫米的平墙定位偏差。未改历史结果。

- **[E2.05-D09 · 为什么重看后反而漏放？](outputs/E2_05_D09/run_20261215_150621_880797/report.md)** 在副本中换回原格旧点，13 次新增漏放中有 12 次恢复拦截。也有一例必须相信新点。

- **[E2.05-K1 · 删点时，要不要把通行记录也撤掉？](docs/E2_05_K1.md)** 临时改方向时，少漏放 7 次，多误停 33 次。留近处提示则少漏放 12 次，多误停 218 次。独立核验通过，两项均无定论。



- [E2.05-D12 · 斜向路线入口回归](outputs/E2_05_D12/run_20261215_151405_128340/report.md) 原路线四组判断核验一致。

- [E2.05-D08 · 运行入口复核](outputs/E2_05_D08/run_20261215_150240_961612/report.md) 两次表格校验失败已保留，修复后 3,744 行全部匹配。

- **[E2.05-D07 · 删门框时，通道还能算空的吗？](outputs/E2_05_D07/run_20261215_145723_805142/report.md)** 两种办法都拦住了上次的漏放。转回去看后却出现另一例漏放。

- **[E2.05-D06 · 门框是在哪一步被忘掉的？](outputs/E2_05_D06/run_20261215_145506_427220/report.md)** 第 8 帧丢失表面证据，第 10 帧连轻量提示也被挤掉。

- **[E2.05-D05 · 等转完头再说往哪走，来得及吗？](outputs/E2_05_D05/run_20261215_145148_506955/report.md)** 提前说明少误停 8 次。尝试给临时改向留余地时，新增了一次约 2 厘米的漏放。

- **[E2.05-D04 · 如果用户突然改方向呢？](outputs/E2_05_D04/run_20261215_144939_312960/report.md)** 同样的容量，预告方向上少误停 8 次，临时改方向时多误停 18 次。仅为开发观察。

</details>

- **[E2.05 正式验证 · 转身前优先记一侧有用吗？](docs/E2_05_W1.md)** 60 组门框中有 11 组同时胜过三项对照，证据不足。独立核验已通过，未采用新默认值。

- **[E2.05 · 转身前记哪边的门框？](docs/E2_05_write.md)** 三个开发布局中，按方向选点只在一个布局少漏了两个动作。

- **[P4 · 多记一次墙角的位置，有用吗？](docs/E2_04.md)** 在有墙场景的 1,680 个候选动作中，多留一条旧记录后，系统漏掉的穿墙风险从 27 次降到 10 次，误拦安全动作的次数从 5 次增加到 14 次。
- **[E2.05 · 现在往前走，身后的墙要记多久？](docs/E2_05.md)** 初步测试中，只保留前方的记录，转身后91 个安全动作也全被拦下。下一步要分清哪些信息值得记、什么时候能删、决定动作前该查哪里。

[按编号查找实验](docs/experiments.md#numbering) · [五个研究板块](docs/实验手册.md) · [研究计划](docs/RESEARCH_PLAN.md) · [项目规范](AGENTS.md) · [框架图](docs/figures/world-model-safety.png) · [可编辑图](docs/figures/world-model-safety.svg) · [E1.8 核验报告][review]

## 本地核验

[连续交互与动态累积 · 四项实验、版本及运行方法](docs/experiments.md#e19) · [空间记忆实现](src/wms/evidence.py) · [核验工具](scripts/e19_gate.py)

使用完整 Git 克隆。已有 `wm_safety` Conda 环境时，在仓库根目录执行以下命令即可检查安装。新环境见下方「复现与核验」。

```bash
source scripts/activate_wm_safety.sh
python -m pip check
PYTHONPATH=src python -m unittest discover -s tests -v
sha256sum --check --quiet docs/results.sha256
```

激活脚本根据仓库所在位置设置 `WM_HOME`，默认在仓库上级目录使用 `data` 和 `checkpoints`。可通过 `WMS_CONDA_ENV`、`WMS_ROOT`、`DATASETS_DIR` 和 `MODELS_DIR` 自定义。脚本保留原有代理设置。

## 研究框架

**已核验的几何基线。** 相机视锥体决定可见表面。RGB-D、内参与位姿将这些表面还原到世界坐标，再按相机中心的欧氏距离筛选。对每个候选动作，[解析 Sweep](src/wms/sweep.py) 沿直线或圆弧求定高胶囊的水平截面与有限墙面之间的最小间距。PyBullet 独立提供评估标签，真实物体坐标不进入观测验证器。

**连续交互原型。** E2.01–E2.04（原 E1.9）已实现脚本驱动的连续相机运动、逐帧有界累积和只读候选查询。当前仅验证静态全高墙、理想位姿及水平中心扫描线。下一步需分离观测偏差与历史互补，并验证候选运动如何影响球形范围、写入、保留与检索。离开视锥不等于离开活动记忆。退出活动范围后只研究完全删除（A）与轻量索引（C）。旧版全量保留（B）仅存档。后退触发后向检索是待验证设想，索引命中无法单独确认当前几何。

**待验证的协同假设。** 同一候选动作可能关联两类证据，一类来自显式三维空间记忆，另一类来自 DiT 的历史中间隐藏特征。计划比较无安全模块、仅几何、仅隐式和融合四组，联合考察漏放、误拒和任务进度。当前实验没有接入视频生成主干，也没有验证长期生成一致性。[主干模型计划][proposal]

## 已核验实验

| 阶段 | 在固定场景中观察到什么 | 核验入口 |
|---|---|---|
| [E1 · 静态物理世界](outputs/E1_static_physics_world/run_20261212_104746_860447/report.md) | 17 项检查通过。1 m 采样漏掉了 4 cm 薄墙。 | [检查表](outputs/E1_static_physics_world/run_20261212_104746_860447/checks.json) · [碰撞距离](outputs/E1_static_physics_world/run_20261212_104746_860447/collision/results.json) · [采样图](outputs/E1_static_physics_world/run_20261212_104746_860447/collision/sampling_sensitivity.png) |
| [E1.5 · 空间感知](outputs/E1_5_spatial_perception/run_20261212_111809_058684/report.md) | 首帧半径 4 m 时球内保留 2,946 点，轴向阈值多保留 165 个球外点。 | [逐帧数据](outputs/E1_5_spatial_perception/run_20261212_111809_058684/results.csv) · [记忆更新](outputs/E1_5_spatial_perception/run_20261212_111809_058684/visualizations/memory_events.json) · [筛选图](outputs/E1_5_spatial_perception/run_20261212_111809_058684/visualizations/selection.png) |
| [E1.6 · 轨迹与字段复核](outputs/E1_6_trajectory_verification/audit_20261213_083811_862615/review_zh.md) | 8 例中有 3 例穿透。仅终点、1 m 采样、逐段相交分别漏掉 3、2、0 例。 | [原始表](outputs/E1_6_trajectory_verification/run_20261212_111839_874205/results.csv) · [重算表](outputs/E1_6_trajectory_verification/audit_20261213_083811_862615/comparison.csv) · [采样位置](outputs/E1_6_trajectory_verification/audit_20261213_083811_862615/sample_positions.json) · [对比图](outputs/E1_6_trajectory_verification/audit_20261213_083811_862615/comparison.png) |
| [E1.7 · Sweep 选型](outputs/E1_7_verification/run_20261213_122213_686999/review_zh.md) | 36 例中 Sweep 与 5 cm 采样逐例同判。CPU 查询中位耗时分别约 9.20 和 297.96 µs。 | [实验设计](experiments/E1_7_verification/design.md) · [逐例判定](outputs/E1_7_verification/run_20261213_122213_686999/results.csv) · [指标](outputs/E1_7_verification/run_20261213_122213_686999/metrics.json) · [对比图](outputs/E1_7_verification/run_20261213_122213_686999/visualizations/comparison.png) |

E1.7 采用 ±1 mm 接触带。仅 `PENETRATION` 拒绝，`CONTACT` 和 `FREE` 允许。Sweep 漏放 **3/20** 条穿透轨迹，误拒 **2/16** 条非穿透轨迹。两个墙边漏放和一个背面漏放促成了下一组观测对照。上述时延只包含单次验证，不含感知与建图。

## E1.8 核验入口

[先读中文审查报告][review] · [查看全部实验代码][code] · [固定提交 be85fa5](https://github.com/kudoumoon/Latent-Explicit-Collaborative-Safety/commit/be85fa57e3389d260d0c414a4027c8cf4b5793b9)

本节链接固定到 E1.8 的独立版本，供研究人员核验。预设机位用于诊断观测覆盖，尚未检验连续运动中的动态累积。中心机位下，四面观测加边界裁剪（Clip）在原 36 例中三态全部正确，在新增 50 例中仍漏放 **6/20** 条穿透轨迹，其中 5 条被判为接触，1 条被判为自由。三个机位复用同一批路径。

| 核验内容 | 直接打开 |
|---|---|
| 实验规则与实现 | [预定方案][design] · [运行脚本][run] · [观测面与裁剪][faces] · [指标与绘图][summary] · [测试][test] |
| 主实验 | [运行目录][primary] · [统计报告][report] · [逐例间距 CSV][csv] · [指标与错误清单][stats] |
| 复现条件 | [配置及输入哈希][config] · [环境与代码版本][env] · [离线场景真值][scene] |
| 实测表面范围 | [中心机位][center] · [负向偏移][minus] · [正向偏移][plus] |
| 主实验图片 | [漏放与误拒对比][compare] · [逐案例分歧图][different] |
| 墙角事后诊断 | [诊断说明][post-report] · [逐例标记 CSV][post-csv] · [汇总指标][post-stats] · [墙角缺口图][corner] |
| 诊断复现 | [诊断目录][post] · [分析脚本][diagnose] · [输入配置][post-config] · [环境][post-env] |
| 首次启动失败 | [原因及错误摘录][fail] · [当次配置][fail-config] |

事后诊断提出了矩形连续性假设，复用了主实验样本。标记为待核验的动作仍按原判定计分。E2 的独立记忆策略研究可查阅[阶段记录](https://github.com/kudoumoon/Latent-Explicit-Collaborative-Safety/blob/4c61509f6f34d1242844be951f2a7f4c6230418a/docs/external_geometry_stage1_review.md)和[各次运行](https://github.com/kudoumoon/Latent-Explicit-Collaborative-Safety/tree/4c61509f6f34d1242844be951f2a7f4c6230418a/outputs/E2_spatial_memory)。E1.8 和 E2 的实现暂留各自研究分支。

## 复现与核验

在仓库根目录使用 Python 3.10 和 [固定依赖](requirements.txt)。几何基线在 CPU 上运行，使用 PyBullet TinyRenderer，无需下载模型或数据集。已有 `wm_safety` 环境可直接运行测试。新环境可按以下方式准备。

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
PYTHONPATH=src python -m unittest discover -s tests -v
sha256sum --check --quiet docs/results.sha256
```

下列命令各自独立。运行前检查版本及未提交改动。E1.6 复核程序读取已归档的固定运行。旧版记录器在系统装有不可执行的 `nvidia-smi` 占位文件时会中止，详见[启动失败记录][fail]。

```bash
git status --short --branch
git rev-parse HEAD
python experiments/E1_static_physics_world/run_e1.py --step 0.02
python experiments/E1_5_spatial_perception/run.py
python experiments/E1_6_trajectory_verification/run.py
python experiments/E1_6_trajectory_verification/audit_baselines.py
python experiments/E1_7_verification/run.py
```

[共享模块](src/wms/)提供相机、几何和运动计算。[实验脚本](experiments/)按阶段组织，[测试](tests/)覆盖几何不变量。每次运行写入 [outputs/](outputs/) 下的独立目录。保留失败记录、配置、版本、指标和图表。大数组、逐次计时和原始日志按 [.gitignore](.gitignore) 保留在实验机，迁移时需单独备份。方法变更先在研究分支审查，获认可后再进入 `main`。

[review]: https://github.com/kudoumoon/Latent-Explicit-Collaborative-Safety/blob/be85fa57e3389d260d0c414a4027c8cf4b5793b9/docs/E1_8_review_zh.md
[design]: https://github.com/kudoumoon/Latent-Explicit-Collaborative-Safety/blob/be85fa57e3389d260d0c414a4027c8cf4b5793b9/experiments/E1_8_observation_coverage/design.md
[code]: https://github.com/kudoumoon/Latent-Explicit-Collaborative-Safety/tree/be85fa57e3389d260d0c414a4027c8cf4b5793b9/experiments/E1_8_observation_coverage
[run]: https://github.com/kudoumoon/Latent-Explicit-Collaborative-Safety/blob/be85fa57e3389d260d0c414a4027c8cf4b5793b9/experiments/E1_8_observation_coverage/run.py
[faces]: https://github.com/kudoumoon/Latent-Explicit-Collaborative-Safety/blob/be85fa57e3389d260d0c414a4027c8cf4b5793b9/src/wms/observed_faces.py
[summary]: https://github.com/kudoumoon/Latent-Explicit-Collaborative-Safety/blob/be85fa57e3389d260d0c414a4027c8cf4b5793b9/experiments/E1_8_observation_coverage/reporting.py
[test]: https://github.com/kudoumoon/Latent-Explicit-Collaborative-Safety/blob/be85fa57e3389d260d0c414a4027c8cf4b5793b9/tests/test_observed_faces.py
[primary]: https://github.com/kudoumoon/Latent-Explicit-Collaborative-Safety/tree/be85fa57e3389d260d0c414a4027c8cf4b5793b9/outputs/E1_8_observation_coverage/run_20261214_074932_347426
[post]: https://github.com/kudoumoon/Latent-Explicit-Collaborative-Safety/tree/be85fa57e3389d260d0c414a4027c8cf4b5793b9/outputs/E1_8_corner_diagnostic/run_20261214_075144_041861
[diagnose]: https://github.com/kudoumoon/Latent-Explicit-Collaborative-Safety/blob/be85fa57e3389d260d0c414a4027c8cf4b5793b9/experiments/E1_8_observation_coverage/diagnose.py
[proposal]: https://github.com/kudoumoon/Latent-Explicit-Collaborative-Safety/blob/be85fa57e3389d260d0c414a4027c8cf4b5793b9/docs/backbone_plan.md
[fail]: https://github.com/kudoumoon/Latent-Explicit-Collaborative-Safety/blob/be85fa57e3389d260d0c414a4027c8cf4b5793b9/outputs/E1_8_observation_coverage/run_20261214_074844_553403/report.md
[fail-config]: https://github.com/kudoumoon/Latent-Explicit-Collaborative-Safety/blob/be85fa57e3389d260d0c414a4027c8cf4b5793b9/outputs/E1_8_observation_coverage/run_20261214_074844_553403/config.json
[scene]: https://github.com/kudoumoon/Latent-Explicit-Collaborative-Safety/blob/be85fa57e3389d260d0c414a4027c8cf4b5793b9/outputs/E1_8_observation_coverage/run_20261214_074932_347426/scene_gt.json
[compare]: https://github.com/kudoumoon/Latent-Explicit-Collaborative-Safety/blob/be85fa57e3389d260d0c414a4027c8cf4b5793b9/outputs/E1_8_observation_coverage/run_20261214_074932_347426/visualizations/comparison.png
[different]: https://github.com/kudoumoon/Latent-Explicit-Collaborative-Safety/blob/be85fa57e3389d260d0c414a4027c8cf4b5793b9/outputs/E1_8_observation_coverage/run_20261214_074932_347426/visualizations/disagreements.png
[corner]: https://github.com/kudoumoon/Latent-Explicit-Collaborative-Safety/blob/be85fa57e3389d260d0c414a4027c8cf4b5793b9/outputs/E1_8_corner_diagnostic/run_20261214_075144_041861/visualizations/corner.png
[center]: https://github.com/kudoumoon/Latent-Explicit-Collaborative-Safety/blob/be85fa57e3389d260d0c414a4027c8cf4b5793b9/outputs/E1_8_observation_coverage/run_20261214_074932_347426/visualizations/center_observations.json
[minus]: https://github.com/kudoumoon/Latent-Explicit-Collaborative-Safety/blob/be85fa57e3389d260d0c414a4027c8cf4b5793b9/outputs/E1_8_observation_coverage/run_20261214_074932_347426/visualizations/minus_observations.json
[plus]: https://github.com/kudoumoon/Latent-Explicit-Collaborative-Safety/blob/be85fa57e3389d260d0c414a4027c8cf4b5793b9/outputs/E1_8_observation_coverage/run_20261214_074932_347426/visualizations/plus_observations.json
[config]: https://github.com/kudoumoon/Latent-Explicit-Collaborative-Safety/blob/be85fa57e3389d260d0c414a4027c8cf4b5793b9/outputs/E1_8_observation_coverage/run_20261214_074932_347426/config.json
[env]: https://github.com/kudoumoon/Latent-Explicit-Collaborative-Safety/blob/be85fa57e3389d260d0c414a4027c8cf4b5793b9/outputs/E1_8_observation_coverage/run_20261214_074932_347426/environment_report.json
[report]: https://github.com/kudoumoon/Latent-Explicit-Collaborative-Safety/blob/be85fa57e3389d260d0c414a4027c8cf4b5793b9/outputs/E1_8_observation_coverage/run_20261214_074932_347426/report.md
[csv]: https://github.com/kudoumoon/Latent-Explicit-Collaborative-Safety/blob/be85fa57e3389d260d0c414a4027c8cf4b5793b9/outputs/E1_8_observation_coverage/run_20261214_074932_347426/results.csv
[stats]: https://github.com/kudoumoon/Latent-Explicit-Collaborative-Safety/blob/be85fa57e3389d260d0c414a4027c8cf4b5793b9/outputs/E1_8_observation_coverage/run_20261214_074932_347426/metrics.json
[post-config]: https://github.com/kudoumoon/Latent-Explicit-Collaborative-Safety/blob/be85fa57e3389d260d0c414a4027c8cf4b5793b9/outputs/E1_8_corner_diagnostic/run_20261214_075144_041861/config.json
[post-env]: https://github.com/kudoumoon/Latent-Explicit-Collaborative-Safety/blob/be85fa57e3389d260d0c414a4027c8cf4b5793b9/outputs/E1_8_corner_diagnostic/run_20261214_075144_041861/environment_report.json
[post-report]: https://github.com/kudoumoon/Latent-Explicit-Collaborative-Safety/blob/be85fa57e3389d260d0c414a4027c8cf4b5793b9/outputs/E1_8_corner_diagnostic/run_20261214_075144_041861/report.md
[post-csv]: https://github.com/kudoumoon/Latent-Explicit-Collaborative-Safety/blob/be85fa57e3389d260d0c414a4027c8cf4b5793b9/outputs/E1_8_corner_diagnostic/run_20261214_075144_041861/results.csv
[post-stats]: https://github.com/kudoumoon/Latent-Explicit-Collaborative-Safety/blob/be85fa57e3389d260d0c414a4027c8cf4b5793b9/outputs/E1_8_corner_diagnostic/run_20261214_075144_041861/metrics.json

## E2.11 / E2.12 写入与管理讨论

[四个开发布局的归档复算与反例](outputs/E2_11_management/run_20261216_131435_901128/report.md) · 仅供讨论，交叉方案为推算，未改变 V1。

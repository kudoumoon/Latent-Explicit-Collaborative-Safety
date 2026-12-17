# E2.06-R2 独立阶段评审 · PASS

只留最新点可能覆盖门框边缘。固定 2.25 米水平范围并限制为 48 个表面槽时，spread 利用空位补存同格较远的旧实测点。相对 last，100 个留出布局中有 32 个至少挽回一次危险放行，且各自没有新增漏放或安全误停。支持预注册的局部机会主张 SPARE。建议下一轮保留 oldest 作为竞争对照。

本判决仅适用于所列冻结包。参照 [ICML 2026 主会评审说明](https://icml.cc/Conferences/2026/ReviewerInstructions) 分维度评价。严谨性 4/4，表达 3/4，意义 2/4，原创性 2/4，信心 4/5。复现与科研诚信均为 PASS。没有发现致命或重大问题，无必须修改项。

## 支持证据

- 实验充分性。每布局三种间隙、两种转头时机和 13 个候选做 78 组配对，只产生一次二元命中。按原始预测复算，25 个布局挽回 1 次，7 个挽回 2 次。双侧 95% Clopper–Pearson 区间为 23.02%–42.08%，反代二项分布两端尾概率均为 0.025，下界超过预设 5%。

- 因果隔离。每布局六个末帧摘要相同，三策略逐帧主表摘要相同。额外点来自上帧尚存记录，主表与合并表共享存储。查询只读并校验反序。先保存预测，再另建物理环境计算标签。未发现目标角、未来帧或真值进入在线判断。实际只执行 600 条无穿透前缀。

- 分母与反例透明。每策略 7800 个候选中危险 4060 个，安全 3740 个。按 last、oldest、spread 顺序，目标危险漏放为 163、141、124 次，分母均为 400。其余 3660 个危险候选均无漏放。放行总数为 3898、3876、3859，未知为 9、8、8。三组各误停 5/3740，均为接触时未知。spread 挽回的 39 次全由明确拒绝实现，无新增放行。

- 完整性与复现。单 CPU 核验清单 2452 项，核对预审、配置、开发检查和正式日志。逐一读取 600 份帧包和 600 份标签包，核对中心行、末帧、前缀及候选最小间隙，核对 28800 条更新和 23400 条预测与逐例表。正式种子连续覆盖 206201–206300。独立审计通过，独立复现记录显示指定三布局共 702 行的非耗时结果与帧、标签均一致。本评审只复算归档，未另启模拟器。

## 反例与局限

- 鲁棒性。spread 在早转和晚转分别挽回 12 和 27 次，仍分别漏放 83/200 和 41/200 个目标危险候选。描述性复核发现 32 个命中布局中有 24 个仍存在其他漏放。206201 早转时，−10° 实际穿入 7.04 毫米，spread 把估计穿入从 0.65 修正到 5.27 毫米并拦住。同段 +10° 实际同样穿入，三组仍都估计有 1.80 毫米余量并放行。

- 最强替代解释是补一个不同的旧点本身就有价值。两种补法共同挽回 14 次，仅 spread 挽回 25 次，仅 oldest 挽回 8 次，三者共同漏放 116 次。206203 晚转穿透门 +20° 实际穿入 4.80 毫米，仅 oldest 拒绝。206204 晚转穿透门 +10° 则仅 spread 拒绝。两者都按位移分配跨格名额，历史会逐帧分化，本轮未确认选最远点的独立增益。

- 效率。last、oldest、spread 的帧间数组峰值为 20096、20544、20544 B，写入中位数为 0.808、0.850、0.848 毫秒。两种补法各有 6285/9600 帧用满表面槽。各策略早晚查询中位数在 31.99–32.45 微秒之间。固定顺序计时，预算排除临时数组、对象与预载输入，无法证明端到端提速或等实际内存。

- 意义与原创性。匹配末帧的门框压力测试揭示了历史代表点选择对擦边判决的影响。贡献集中在现有保留规则的受控诊断。静态竖墙、理想位姿、单行深度和人工间隙限制外推，未验证动态环境、变形边界、生成主干或真实事故率。

## 轻微问题

- 展示上建议并列接触放行率与接触识别率。三者均放行 395/400 个真接触，按 last、oldest、spread 顺序仅 66、90、89 个被判为 CONTACT。报告已提供交叉表，正文并列可防止误读。

## 证据不足的延伸主张

- spread 普遍优于 oldest 或最远点规则具有独立因果优势

- 命中布局已消除漏放或系统已可靠识别接触

- 等实际资源开销、端到端提速或零成本

- 闭环事故减少以及跨场景、动态物体、变形边界或生成主干的泛化

## 评审对象与证据

- experiment_id `E2.06-R2`
- run_id `run_20261215_170408_613572`
- reviewed_commit `a2281f739aa359d63954a1abe764d5e6452ba0d6`
- snapshot_hash `c5f259d3d2db2adbf793a074c76aa16bd6ad23367638e6a9aaa5e5d923d95db1`
- design_hash `2cb28eef3f10b78b169c693de8f6055590f1a62b1c5bb5f24a945dd57eef4c6a`
- reviewer_session_id `/root/spare_final`
- reviewed_at `2026-12-15T17:12:28.906909+00:00`

<details><summary>冻结材料及配套审计与复现记录</summary>

- `design.md`
- `design_review/v1.json`
- `config.json`
- `input_manifest.json`
- `development.json`
- `commands.txt`
- `run.log`
- `environment_report.json`
- `checks.json`
- `snapshot_manifest.json`
- `code/experiments/E2_06_spare/run.py`
- `code/experiments/E2_06_spare/stress.py:21-155`
- `code/experiments/E2_06_range/spare.py:15-68`
- `code/experiments/E2_06_range/field.py`
- `code/experiments/E2_05_keep/stream.py`
- `code/src/wms/evidence.py`
- `code/experiments/E2_05_write/door.py:66-92`
- `raw/206201_early_PENETRATION/frames.npz`
- `raw/206201_early_PENETRATION/labels.npz`
- `raw/206201_early_PENETRATION/trace.json`
- `raw/206201_early_PENETRATION/predictions.json`
- `raw/206203_late_PENETRATION/predictions.json`
- `raw/206204_late_PENETRATION/predictions.json`
- `execution.csv`
- `events.csv`
- `results.csv`
- `cross.csv`
- `clusters.csv`
- `metrics.json`
- `report.md`
- `integrity_audit/decision.json`
- `reproduction/decision.json`

</details>

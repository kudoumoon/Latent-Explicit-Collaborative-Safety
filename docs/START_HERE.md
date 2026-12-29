# LECS · 快速上手

[中文首页](../README.md) · [English](../README.en.md) · [证据地图](PAPER.md) · [研究历程](HISTORY.md) · [分支快照](BRANCHES.md)

## 一分钟核验

使用 Python 3.10 或更高版本。首次获取仓库时，可只下载主线的最新快照。

```bash
git clone --depth 1 https://github.com/kudoumoon/Latent-Explicit-Collaborative-Safety.git
cd Latent-Explicit-Collaborative-Safety
python3 scripts/evidence_demo.py
python3 scripts/check_public.py
```

这两条 Python 命令仅使用标准库，不会调度服务器、下载权重或修改实验记录。需要历史分支和早期提交的复算请使用完整克隆。已有工作区直接在仓库根目录执行两条 Python 命令即可。

- [演示](../scripts/evidence_demo.py)从 [F3 资产统计](goal/E4_68E_data/profile.json)与 [G 首轮评分](goal/E4_68G/results/g68score1.json)读取抽屉案例、预测误差与错位对照。三种运动的原指令标签来自每种趋势下 13/13 一致的统计。模型的 4/4 漏警对应第 7 组全部危险候选。
- [公开检查](../scripts/check_public.py)核对四份清单共 1,023 项、F 和 G 的回执、输入关联以及主要页面的本地链接。它可以发现归档变化。独立训练和重放仍需原始资产。
- [V3 逐例查看器](e215/LECS-V3.html)可在检出后用浏览器直接打开。选择 D02 中的种子 215112 和栏杆场景，查看临界动作的观测、压缩和复核，再与 215102 对照。

## 按问题阅读源码

| 科学问题 | 直接入口 | 如何核验 |
|---|---|---|
| 身体沿原动作经过什么空间 | [Sweep](../src/wms/sweep.py) · [几何](../src/wms/geometry.py) | [E1 与 E2 证据](EVIDENCE.md) · [早期复算](REPRODUCE.md) |
| 哪些表面和空闲证据值得留下 | [V3 设计](E2_15_V3.md) · [D02 实现](../experiments/E2_15_directed/run.py) | [V3 证据边界](V3_STATUS.md) |
| 风险预警和来源提名如何独立工作 | [C17 接口](../experiments/E4_67C17_intent/reader.py) · [使用约定](goal/E4_67C17/delivery.md) | [C17 复核](goal/E4_67C17/audit.md) |
| 后续观察能否反驳当前依据 | [V4 动态回放](../experiments/E4_68E_foresight/live.py) · [写回](../experiments/E4_68E_foresight/writeback.py) | [E4.68-E 反馈与反例](goal/E4_68E/README.md) |
| 新隐式读出用了哪些历史信息 | [模型](../experiments/E4_68G_relations/model.py) · [学习](../experiments/E4_68G_relations/learn.py) · [局部回复](../experiments/E4_68G_relations/feedback.py) | [评分](../experiments/E4_68F_relations/score.py) · [G 首轮报告](goal/E4_68G/README.md) |

![第二代早调节读出的训练与推理信息流](figures/overview/reader.svg)

五个时槽均由决策前整段视频计算。它们适合比较同一决策时刻的不同历史，不能用作更早时刻已经可得的在线状态。图中的历史位置与风险共享底层表示。每条候选独立查询，只有执行过的动作与合法获得的观测才能更新世界状态。

## 数据和复现级别

| 目标 | 所需资源 | 可复现的内容 |
|---|---|---|
| 检查现有结论 | 本仓库、Python 标准库 | 演示、公示结果重算、摘要与回执核验 |
| 重做几何开发实验 | [早期依赖](../requirements.txt)、对应提交、原始输入 | [E2 复现](E2_reproduction.md)与 [V3 比较](REPRODUCE.md) |
| 重训隐式机制 | 获授权的 SafeMoveBench 训练数据、HY 权重、对应适配器或已核验的历史缓存、GPU | [F3 资产边界](goal/E4_68E_data/README.md) · [F 采集与预处理](goal/E4_68F/reproduce.md) · [G 训练与对照](goal/E4_68G/reproduce.md) |

[训练参数表](goal/E4_68G/results/commands.tsv)每行使用一个新输出目录。表中 F3、任务号是输入别名，具体依赖见[提交登记](goal/E4_68G/results/runs.csv)。早期 requirements.txt 无法单独构成 HY 训练环境。训练数据、模型权重和受限逐例文件需要另行获得授权。

## 主实验与版本

- **论文复核**　先看[主张、反例与主实验设计表](PAPER.md)。锁定母场景划分、输入可见时间、控制组、内存与复核成本、未决处理，再区分离线候选和实际执行。
- **版本选择**　`main` 汇总可阅读的归档，`research/e4-v2` 保留本轮研究现场。V3 与 C17 冻结。V4 和第二代隐式读出仍为开发版本。引用结果时固定提交和相应运行号，见[分支表](BRANCHES.md)。
- **历史记录**　[按阶段](HISTORY.md)或[按编号](experiments.md)查找实验，再读对应审查。根目录的 [早期方向决议](../DIRECTION_DECISION.md)、[阶段进度](../GOAL_STATUS.md)与[早期证据矩阵](../EVIDENCE_MATRIX.md)保留形成时的判断。
- **图形**　[抽屉动画、深度复核图与两张矢量图](figures/overview/README.md)可独立查看与再生成。开场动画根据 F3 关节记录重绘。深度复核图来自独立的 C5 回放。

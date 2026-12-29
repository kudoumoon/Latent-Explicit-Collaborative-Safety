<div align="center">

# LECS · Latent-Explicit Collaborative Safety

**画面相同，前进的距离也相同，为什么只有一次会撞上？**

[English](README.en.md)　·　[快速上手](docs/START_HERE.md)　·　[论文证据地图](docs/PAPER.md)　·　[实验历程](docs/HISTORY.md)　·　[分支与快照](docs/BRANCHES.md)

[主实验前的 CPU 研究与审查](docs/cpu_study/README.md)

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="docs/figures/overview/drawer.png">
  <img src="docs/figures/overview/drawer.webp" width="100%" alt="同一抽屉回缩、静止或伸出。决策时都伸出 23.5 厘米，同向前进约 1.02 米，只有继续伸出时会穿透。"/>
</picture>

<sub>SafeMoveBench F3 · 第 7 组　按抽屉运动记录重绘，厨房外观为示意。实线为历史，虚线为模拟器评分。　<a href="docs/figures/overview/drawer.png">结果静帧</a> · <a href="docs/figures/overview/README.md">动画与数据来源</a></sub>

</div>

## 同一帧画面，三种运动后果

动画停在 **0 秒**时，三个抽屉都伸出 23.5 厘米。实验中，三段历史的末帧 RGB 和深度完全相同。用户想前进约 1.02 米。抽屉正在回缩时，最近仍有约 32 厘米间隙。它保持静止时，间隙约 17 厘米。它继续伸出时，约 **0.93 秒**后就会穿透。

这是 [SafeMoveBench F3 第 7 组](docs/goal/E4_68E_data/README.md)的模拟器真值。在这组的 102 个候选中，E4.68-G 的主模型漏警了全部 4 个危险动作。**如何让过去发生的变化真正影响这一步的风险判断？** 这是我们正在研究的问题。

<details>
<summary>查看三段历史及四条候选轨迹的间隙</summary>

![第 7 组抽屉的三种运动在决策时刻相交，右侧是候选动作最小间隙](docs/goal/E4_68E_data/sample07.png)

实线是已经观测的历史。虚线是独立评分使用的模拟器演化。候选动作没有写回历史。
</details>

## 显式记忆与隐式表征如何配合

LECS 研究交互式世界模型如何在用户移动前核验一条轨迹。即使障碍已经离开视野，DiT 仍可提名值得回看的历史区域。显式记忆负责核验障碍是否仍在路径上，协同决策器再判断能否通行。

<img src="docs/figures/overview/system.svg" width="100%" alt="用户动作并行查询显式空间记忆与 DiT 历史。物理覆盖引导隐式读取，风险和物证位置引导复核，统一决策器综合两侧信息。"/>

| 机制 | 对一次 Movement 的作用 | 实现与状态 |
|---|---|---|
| 显式空间记忆 | 在世界坐标中维护表面与空闲证据，检查身体沿轨迹扫过的空间，允许合法接触 | [V3 冻结基线](docs/V3_STATUS.md) · [V4 动态有效性研究](docs/goal/E4_68E/README.md) |
| DiT 隐式读取 | 预测动作风险，独立提名值得核验的历史帧与局部区域。即使预警低，仍可提名 | [C17 离线接口](docs/goal/E4_67C17/delivery.md) · [第二代读出](experiments/E4_68G_relations/model.py) |
| 协同决策 | 按预算分配复核，依据有效物证决定允许、阻止或暂缓。局部查空不能证明整条路可通行 | [受控纠错](docs/goal/E4_68C/README.md) · [实测深度复核](docs/goal/E4_68G/feedback.md) |

<details>
<summary>展开第二代隐式机制，查看历史特征如何参与动作风险与物证定位</summary>

![五个时槽的多层 HY 表征经动作调节，以物证集合权重聚合局部意见，分别输出风险和历史位置](docs/figures/overview/reader.svg)

E4.68-G 的 early 读出联合使用冻结 HY 的第 9、21、33 块。运动在第一次非线性变换前混合投影基。局部意见的加权均值和方差参与风险计算。三组各 12 维的线性瓶颈仍然存在。[训练约定](docs/goal/E4_68G/protocol.md) · [损失与模型](experiments/E4_68G_relations/model.py) · [独立审查](docs/goal/E4_68G/audit.md)
</details>

## 一次复核，查哪里会改变判决？

在另一组[受控回放](docs/goal/E4_68C/README.md)中，一根细柱向用户移近了 14 厘米。V3 允许前进 0.60 米，风险读出也只有 0.232。此时，独立的物证定位仍然提名了第 8 帧的第 86 块。

![同一条候选轨迹，查第 59 块漏放，查第 86 块发现 224 个严格穿透点，纠正误放](docs/figures/overview/evidence.png)

两种方法**各查一块**。查旧位置的第 59 块没有命中，误放仍然存在。查第 86 块时，显式核验找到 224 个穿透点，协同决策器据此拒绝了这条候选。图中采样位置由场景几何重建，两次判决来自[逐例记录](docs/goal/E4_68C/c68dispatch1.dispatch_requests.csv)。候选动作均未执行。

## 目前能证明什么

| 实验 | 实测结果 | 解释边界 |
|---|---|---|
| [V3 · D02](outputs/E2_15_directed/run_20261216_175600_247659/report.md) | 19,520 字节快照下，384/384 个判决与无槽损参考一致 | 两者都漏放了 8/72 次穿透 |
| [C5 · E4.68-C](docs/goal/E4_68C/README.md) | 三次拟合各纠正 28/28 次原有误放，合计复核从 257 块降到 112 块 | 同一开发回放上的事后比较。568 个自由与 44 个接触动作维持许可 |
| [动态回放 · E4.68-E](docs/goal/E4_68E/README.md) | 传播旧空闲证据后，复查 32 列与全查 416 列的判决在 567/567 个分支上一致 | 其中 348 个分支仍未决 |
| [F3 · E4.68-G](docs/goal/E4_68G/README.md) | HY 对活动首触代理的前四命中为 41/78，同结构深度对照为 30/78 | 移位 HY 后 1,307/1,326 个候选换了首址，仅 5 个改变预警 |

这些实验的环境、预算与分母不同。定位改善尚不能证明闭环碰撞率下降。当前归档至 **E4.68-G 首轮**，后续干预待核验。独立场景泛化和连续执行留给主实验。[论文主张与反例](docs/PAPER.md) · [当前研究目标](docs/goal/E4_68G/GOAL.md)

## 用公开记录复核

在仓库根目录使用 Python 3.10 或更高版本。以下命令只读本地文件，无需安装依赖、下载模型或连接 GPU。

```bash
python3 scripts/evidence_demo.py
python3 scripts/check_public.py
```

第一条展示抽屉样例、风险误差和物证移位对照。第二条核对归档、训练回执和文档链接。独立重训需要授权数据与权重，见 [F 采集](docs/goal/E4_68F/reproduce.md)和 [G 训练](docs/goal/E4_68G/reproduce.md)。

[源码导览](docs/START_HERE.md) · [V3 逐例查看器](docs/e215/LECS-V3.html) · [完整实验编号](docs/experiments.md) · [主实验设计](docs/PAPER.md) · [早期基线与失败记录](docs/EVIDENCE.md)

# H5 复现说明与审查结论

[实验前协议](protocol.md) · [主报告](README.md) · [主实验准备](main.md) · [逐任务指纹](results/runs.json) · [优化轨迹](results/optimization.json)

**结论**　允许作为开发证据归档。拒绝将四址运动更新、无条件并集或冲突保护直接替换现行预警。冻结 G4 和 H 的既有证据，保留仅中心重训作为挑战臂。H5 新拟合的是显式运动修正，未训练新 HY 主干。跨时对应仍有定位依据。主实验需将学习选址和预警优先级独立开关。

## 两轮独立审核

- 预审从表征、物理与反方视角锁定同址购前比较、错位与同母组错史、免费中心重训、稳定动作损害和母场景分组。13 组训练数据的 90 对换史并不独立。响应特征对互换两窗口速度不变，不能推断模型掌握了完整时间动力学。
- 第一位独立审稿人核验 H5 协议、实现、分折和本地回执。16 次拟合未见把 G4 的跨折结果送回训练。完整补查的 Brier 在四折以及去掉任一母组后都劣于同权重购前。两次跨线也由中心速度和一种错址复现。对照保留末点和所有帧有效性。未通过替换条件。
- 保护门在看到新增漏警后才提出。[独立预审条件](protection.md)先于保护门计算，不能视作独立确认。另一位终审人复算 [C、D 记录](results/h68check1.json)，对齐 23 条旧警分歧，确认投影保护会恢复 11 次自由误警。只有历史 6 具备部分保留的选择空间，其中没有丢失的危险。历史 12、21、24、30 中包含全部 7 条新漏警，策略对这些历史的分歧全部保留。现有试验不能证明对同史动作有精确选择性。
- 两名审稿人核对本地可见的代码、记录和摘要。私有逐例数组留在服务器，未向审稿人传输。独立审查并非全流程独立重训。主执行端另用下方私有程序复算。

## 无需模型的公开复核

在研究分支根目录执行，Python 3.10 以上。验证回执链、分折、计分恒等式、消融、保护门、C5 和 D4 逐条判决。不会构造传感器真值或执行用户动作。

```bash
sha256sum --quiet --check docs/goal/E4_68H5/public.sha256
python3 -I -B -S docs/goal/E4_68H5/verify.py
```

## 授权环境的重放

从 [F](../E4_68F/README.md)、[G](../E4_68G/final/README.md)、[H](../E4_68H/reproduce.md) 的相应快照与已核验依赖恢复。各任务的提交、输入清单摘要、起止 UTC、日志摘要和退出码见 runs.json。Python 3.10.12、NumPy 1.26.4、Torch 2.8.0，CPU 双精度，BLAS 单线程，无随机初值。主干与已有数据保持原精度。H5 没有启动新 GPU 作业。

按下列顺序在各自提交中执行 `python -B -m experiments.E4_68H5_update.<模块> <参数>`。OUT 始终为新建空目录，其他名字替换为该任务的完整输出目录。F3 为已核验的 F3_13_joint_v2 训练包，PUBLIC 为 f68prep1/public.npz，TARGET 为 f68targ1/targets.npz。

| 任务 | 模块 | 参数 |
|---|---|---|
| [h68sample1](results/h68sample1.json) | observe | OUT F3 PUBLIC g68observe1 h68tiles1 |
| [h68update1](results/h68update1.json) | fit | OUT PUBLIC TARGET h68sample1 h68tiles1 g68map1 |
| [h68judge1](results/h68judge1.json) | evaluate | OUT PUBLIC TARGET h68sample1 h68update1 h68tiles1 g68map1 h68replay1 |
| [h68check1](results/h68check1.json) | recount | OUT h68judge1 |
| [h68guard1](results/h68guard1.json) | protection | OUT PUBLIC h68update1 TARGET h68judge1 |

原始备份目录下每个任务保留 manifest.sha256 和 files 目录。授权环境下使用 `python -I -B docs/goal/E4_68H5/private.py "$BACKUP"` 校验全部文件和各预警。私有参数、深度、逐例分数和完整日志不公开。匿名越线案例使用零起序号。

- judge 的 metrics 以 before 为共同比较项。effects 是 measured 分别相对各对照。wrong1/2 只错置付费项。中心速度对照仍有付费末帧及三帧有效性。free 表示仅中心重训后叠加到 G4，static_free 表示不带 G4 的纯几何与中心运动。它们都需要读取历史中心。
- check 的 warnings.danger_histogram 每行依次为方案、来源类型、是否缺少两类静态提示、动作三史标签是否变化、是否预警、数量。类型 0、1、2 分别为未获直接代理、活动部件代理、固定位置支持。gap 是全域中心和四址非中心都没冲突。guard 的 center 只取免费中心，不使用 gap。guard 中 wrong1/2 错配的是仅中心模型的偏移。
- 动作与物理判决解耦。paired.py 支持预警和判决两种输入，执行保持空值。recount.py 复算旧表，未生成新物理观测。校验模型、采集时间、样本独立性和时钟是上游责任。

## 测试与故障记录

第一版单测误把远离动作的高斯核尾值当成严格零。修正为解析期望，未改变模型、阈值和评价规则。第一次回放期间 SSH 控制连接中断，核对独立 tmux 和唯一运行目录后继续原任务，没有重复启动。H5 七个服务器任务均以 0 退出。两次完整套件分别为 2,287 项及 2,289 项，最终 H 系列专项 53 项。服务器同时执行了历史结果清单验证。公开汇总无法检验实时吞吐、运动界是否适用于真实环境或独立泛化。

# E4.68-I　复现与审查

[研究结论](README.md) · [首次预案](protocol.md) · [物理回放与归因](extension.md) · [公开中心支持](support.md) · [保护迁移与混合队列](confirm.md) · [原指令核算](residual.md) · [任务和文件指纹](results/runs.json)

## 审查结论

允许作为开发结果归档。保留独立空间保护作为待检验候选。暂缓默认替换、V4 发布和主实验。没有引入新模型权重、改变阈值或使用跨环境留出。

- 观测、运动归因和调度三方在运行前分别复查了标签、样本和成本。第一位独立审稿人指出，峰值按地址分摊后取最大同时改变了修正强度。错址和换段对照均纳入。G4 去事件仍保留几何和对应质量。二维投影作为补查目标只依赖末帧，故追加单帧复现和已有回复预测选址。
- 第一位审稿人按 E 的三份 CSV 独立重算 I4，并复现主预算的选址与判决文件摘要。发现分开演化的队列里没有一队同时具备新增拒绝和新增许可机会，推动 I9 混合编组。I2、I3 和 I5 的母组统计、计数恒等式和文件摘要也经复查。
- 独立终审核对服务器备份与本地 11 份完成摘要，查看失败日志，复算关键逐例表。I7 和 I8 恢复相同的五条预警，三帧及两端点保护均同。I8 去旧门的 direct 同时检查已购非中心，须与同样检查已购深度的 paid_sphere 比较，两者逐条相同。I3 的三次新增来自同一母组同一扩展动作的三段历史。同史随机保留相同数量动作的期望也为三，这项比较不等同于随机选址。
- 终审另用 E 公开表重建 I9 的 30 种策略和 30 种编组共 900 项，重现付款顺序摘要。不同编组重复使用相同历史。各组普遍只有三至四队有双向机会，不支持外推实际交互吞吐。原指令漏警 3 条，资料不足以比较用户群体失效率。
- 主执行端另行复核私有全量文件指纹、预警分歧、来源、两次保护与两组主预算判决账簿。独立审查没有重新训练主干或独立生成传感器数据。

## 可公开核对

在研究仓库根目录执行。两项核对只需 Python 3.10 以上的标准库和 sha256sum。全部候选、失败与备份版本的指纹见 runs.json。公开文件包含去标识汇总，原始传感器、逐例分数、运行环境与完整日志留在项目服务器。测试使用已有研究依赖。

```bash
sha256sum --check --quiet docs/goal/E4_68I/public.sha256
python3 -I -B -S docs/goal/E4_68I/verify.py
PYTHONPATH=.:src python -B -m unittest discover -s tests -p 'test_e468i*.py' -v
```

服务器完整环境为 Python 3.10.12、NumPy 1.26.4、PyTorch 2.8.0。使用 CPU，BLAS 单线程，核对冻结的 G4、H5 和 E 输出，未重新采集 HY。I2 的错史、I1 的稠密扫描和 I5 的实例身份只用于归因。I3 选址后读取深度，随后接入标签及回执库。I6 验证训练包 78 个深度与有效位文件，哈希验证的读盘不计作传感器请求。I4、I9 按既有列头在同进程内隔离排序和评价字段，没有操作系统级盲评。

## 授权环境复现

沿用 [F](../E4_68F/README.md)、[G](../E4_68G/final/README.md)、[H5](../E4_68H5/audit.md) 原封存输入。按 runs.json 的提交依次运行，每个 OUT 为新建空目录。F3 指 F3_13_joint_v2 的训练包，PUBLIC 和 TARGET 分别是 f68prep1/public.npz 与 f68targ1/targets.npz，其他任务号代表相应输出目录。除最后一项外命令为 `PYTHONPATH=.:src python -B -m experiments.E4_68I_convergence.<模块> <参数>`。

| 运行 | 模块 | 参数 |
|---|---|---|
| [i68trace2](results/i68trace2.json) | trace | OUT F3 PUBLIC TARGET h68judge1 g68map1 g68labels1 |
| [i68angles1](results/i68angles1.json) | angles | OUT F3 PUBLIC h68judge1 i68trace2 |
| [i68bind1](results/i68bind1.json) | bind | OUT PUBLIC TARGET h68update1 g68map1 h68judge1 |
| [i68review1](results/i68review1.json) | review | OUT F3 PUBLIC TARGET h68update1 g68map1 g68labels1 |
| [i68decision1](results/i68decision1.json) | decision | OUT |
| [i68owner1](results/i68owner1.json) | ownership | OUT F3 PUBLIC h68judge1 i68bind1 |
| [i68last1](results/i68last1.json) | last | OUT F3 PUBLIC TARGET h68update1 g68map1 g68labels1 i68review1 |
| [i68support1](results/i68support1.json) | support | OUT PUBLIC h68update1 TARGET h68judge1 |
| [i68transfer1](results/i68transfer1.json) | transfer | OUT PUBLIC h68update1 h68sample1 TARGET h68judge1 |
| [i68mixed1](results/i68mixed1.json) | mixed | OUT |
| [i68join1](results/i68join1.json) | `PYTHONPATH=.:src python -B docs/goal/E4_68I/residual.py` | OUT i68transfer1 h68judge1 TARGET g68map1 |

按任务号封存到 BACKUP 下各子目录的 files 文件夹后，可执行 `python3 -I -B -S docs/goal/E4_68I/private.py "$BACKUP"` 复核本轮原始封存。新运行的时钟、配置路径和日志不会与原始运行完全相同，应另建指纹。主机执行逐项记录状态、命令、环境、资源与起止时刻，统计结论不得从仅有文件名的目录推断。

## 回归与失败

- i68trace1 在首次联接时因 collision 表无 history_key 退出，退出码 1。封存原始错误。修正为每场景核验 102 个唯一候选键与请求、物理标签和碰撞表的完整集合，用 fixed_visibility 的历史字段交叉核对。i68trace2 从头执行，无跳过。
- I5 本地首版导入依赖 PyTorch，推迟到使用冻结读出的运行入口后通过。第一次在临时目录复核私有备份时上游 E 数据相对路径未正确映射，独立目录改正后通过。两者未产生科研指标。
- i68test1 运行当时的 26 项专项和 2,315 项全量回归。i68test2 在最后一版实验模块上通过 30 项专项及 2,319 项全量回归，既有 docs/results.sha256 也通过。后续 i68join1 为文档目录内的只读复算程序，运行前再次通过 30 项专项。独立任务树固定提交，不修改正在执行的代码。

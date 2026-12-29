# E4.68-F · 复现与证据范围

[主报告](README.md) · [协议](protocol.md) · [任务](results/runs.csv) · [参数](results/commands.tsv) · [哈希](results/manifests.json)

## 在公开仓库核对结果

从研究分支根目录运行下列命令，Python 3.10 及以上即可核对公开汇总。清单与核验脚本只证明记录与分母是否自洽。独立重算模型预测需要获准使用真实数据、权重和私有运行文件。

```bash
sha256sum --check --quiet docs/goal/E4_68F/public.sha256
python3 -B docs/goal/E4_68F/verify.py
```

## 在授权环境从头运行

硬件为 RTX 5880 Ada，驱动 570.124.06。Python 3.10.12，PyTorch 2.8.0，NumPy 1.26.4，Pillow 11.3.0。复用既有 HY-WorldPlay、NoPeWorld 适配层、E4.56 绑定与固定提示缓存。权重清单见 [E4.66-C](../E4_66C/weights.sha256)。读取的是冻结 HY 的首 34 个双流块，取 9、21、33 号块的原生 BF16 输出，未训练 HY 参数。原适配器初始化时核验并加载旧头，采集前丢弃，读出不依赖该头。

1. 先核验授权范围与 [F3 清单](../E4_68E_data/README.md)。只使用 train，校验清单自身以及全部成员。缓存与权重离线使用。原始数据、逐例评分、私有地址和权重均不入公开库。
2. 在隔离工作树中按 [任务登记](results/runs.csv) 的提交版本和 [命令表](results/commands.tsv) 的顺序与依赖运行。每行创建独立空目录 OUT。F3 表示交付根，E452_PACK 为已核验提示缓存，其他任务号替换为相应输出路径。首次失败的 f68cap1 保留用于审计，复现直接使用 f68cap2。每个计算入口分别执行 `python -B -m experiments.E4_68F_relations.<module> <arguments>`。test 为项目完整回归，需预先加载项目的旧版兼容环境。代码目录见[这里](../../../experiments/E4_68F_relations/)。
3. 设备由服务器任务锁绑定，采集时 CARD 是物理编号，CUDA_VISIBLE_DEVICES 由租约注入该卡 UUID，逻辑设备仅一张。A 指向已核验的 HY 资产目录。设定 CUBLAS_WORKSPACE_CONFIG=:4096:8、PYTHONHASHSEED=0，关闭 TF32。原始采集在卡 1 申请 33792 MiB，START_MIB=32256，CAP_MIB=30600。单进程峰值按 NVML 采样 26440892416 字节。首条重复采集并比较标准末四槽，其余逐条检查末四槽和全层有限值。39 条原生文件共 9769529835 字节，含同时存档但不进入训练的 VAE 潜变量。
4. 以 12×12 原图网格对应 30×52 隐藏网格。每帧中心 (6,6) 是稀疏深度样本，非中心只在付费模块使用。输入包只含公开数值，RGB 在采集端全幅可见。HY 因果边界为整段 49 帧，五个时槽是名义索引。中心深度历史与末帧有向变化并未从 absolute 臂删除。主对照仅改变 HY 分支。手工投影偏好使用公开的全候选运动平面，不能直接推广到只提供一条命令的服务。
5. 标签包校验完整候选键和派发顺序。接触合法。训练按 13 个母场景做四折，折内仅构造训练目标，训练脚本属于受信进程，未声称实现生产级文件隔离。三个种子各自保留 4 份权重和逐轮损失。风险为三种子概率均值，来源和同步点为 logits 均值，先封存再由独立脚本评分。各次运行的原始 JSON 哈希与路径代号在清单中，公开副本使用紧凑、键排序 JSON。运行过程中不得复用已存在的输出路径。
6. 还原报告时，取各运行的 done.json、summary.json、training.json、config、commit、run、start、end、exit、run_device 及 manifest.sha256 组织为按任务号划分的回执目录。run 是对应运行目录名，config 为 shell 转义的入口与参数。运行 `python3 docs/goal/E4_68F/export.py RECEIPTS NEW_DIRECTORY` 生成去路径的公开数据。原始日志与明细保留在服务器，导出不传输明细。

## 主要结果的阅读方法

- [深度](results/f68score0.json)、[多层与消融](results/f68score1.json)、[增量深度](results/f68score2.json) 中，methods 下带种子后缀的是单次初始化，无后缀为三种子平均。all 是候选或配对汇总，macro 为有分母母场景的等权均值。logit 为从概率取对数几率，不裁剪饱和项。仅单种子对应各自的分数，均值概率再取 logit 与各模型分数平均不同。interventions 为错位和整史替换，attribution 为去增量和替换增量。
- [同史部位](results/f68local1.json)比较两个危险动作各自的支持集合。正交叉差只表示相对偏好提高。[局部交换](results/f68swap1.json)按种子保留原始 logit 差、方向、控制动作响应与匹配质量。两项均不能直接推导真实动作许可。
- [回看](relook.md)与[首票冻结对照](adaptive.md)都先记录购买地址再评分。f68look0/1/2、f68keep0/1/2 依次对应 depth、future、anchor。每个动作独立提名四个时空地址与同史全动作合购四个空间块使用不同预算、帧号和分母。保留实验的 joint 允许同一动作同时在投影和反证两个通道各获一次分数。
- 追加的 [signed](results/f68look3.json) 与 [留二](results/f68keep3.json) 使用去掉同步点监督的读出。future 的三个单种子回看对应 [6801](results/f68look4.json)、[6802](results/f68look5.json)、[6803](results/f68look6.json)，没有为各自另选参数。
- F7 [几何与冻结读出](results/f68min1.json) 在均值概率上做修正。F8 [带几何训练](results/f68score3.json) 和 [加性对照](results/f68res1.json) 对齐逐种子顺序。[部位复测](results/f68local2.json) 使用同一支持集。两项 [HY 回看](results/f68look7.json) 和 [深度回看](results/f68look8.json) 对应 [HY 留二](results/f68keep7.json) 和 [深度留二](results/f68keep8.json)。
- 任务表使用 UTC。test 行的 discover 表示套件发现模式。最后一次的 [原始计数节选](results/f68test5.txt) 分列 F 专项与全量，两者重叠。
- [配对计数](paired.json) 独立于汇总导出。在授权环境执行 `python3 -B docs/goal/E4_68F/paired.py "$LOOK1/relook_actions.csv" | diff - docs/goal/E4_68F/paired.json`。LOOK1 是任务 f68look1 的原始目录。核对个例的方法见 [独立审查](audit.md)。

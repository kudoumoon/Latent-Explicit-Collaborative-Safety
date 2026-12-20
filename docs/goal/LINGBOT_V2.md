# LingBot-World 2.0 作为第二主干

2026-12-20 UTC · P2 · **源码与样例静态核对通过，权重未下载，推理未复现。**

[研究方案](../RESEARCH_PLAN.md#L123)将 LingBot 列为跨架构验证。先维持 HY 的开发与消融，再用 [1.3B Causal-Fast](https://huggingface.co/robbyant/lingbot-world-v2-1.3b-causal-fast/tree/7e36a5f919f86cb4255cc9bfc30adb44963fbde1) 验证观测接口和跨主干假设。14B 只在具有可区分的预测、资源预算及独立预审后做规模确认。两种规模的结果分报。第二主干不能补救同一开发集上缺少新场景、真值或公平对照的问题。

复现负责人可按[推理交接单](LINGBOT_HANDOFF.md)准备环境和两份原始记录。

## 研究问题

HY 在新预测之前对检索历史联合重算。[LingBot 的缓存](https://github.com/Robbyant/lingbot-world-v2/blob/1895d300d8ac936401689b26389f51cbd36530eb/wan/modules/model_fast.py#L119-L162)可保留旧条目并移动槽位，当前块在各步更新，结束还要用 [x0、零时间的前向](https://github.com/Robbyant/lingbot-world-v2/blob/1895d300d8ac936401689b26389f51cbd36530eb/wan/image2video.py#L803-L841)写回。若 HY 上保护旧观测的效果来自阻断后写影响，天然单向缓存中的历史项应在保留期间不随新块重算。应先跟踪来源相同的项。移槽、重新编码位置和驱逐要区分。先做不改结果的结构验证，若原生路径已满足约束，则同一约束只能做零干预对照。不能把两次相同调用充作有效处理与对照。

接口按语义对齐。记录来源和时间、真实可用的历史、当前运动条件、第一步去噪和最终写回。保留 K/V 与 DiT 块输出的区分。LingBot 的[相对相机与 Plücker 条件](https://github.com/Robbyant/lingbot-world-v2/blob/1895d300d8ac936401689b26389f51cbd36530eb/wan/image2video.py#L680-L710)要核对坐标约定与实际时序，不把 HY 的键盘动作码、绝对层号或名义位移直接套过去。若需要强行注入实测视频历史，须与官方单图条件路径分开报告，并重审干预。

## 已核与未核

- [固定代码](https://github.com/Robbyant/lingbot-world-v2/blob/1895d300d8ac936401689b26389f51cbd36530eb/README.md)、许可、样例 03 等共 32 个文件在[清单](../../configs/backbones/lingbot-v2-1.3b.json)。仅登记公开文件名、长度和哈希。1.3B 的六片 DiT 与索引共 6,838,201,925 字节。[共享组件](https://huggingface.co/robbyant/lingbot-world-v2-14b-causal-fast/tree/5c33dd40b213598c418fd25bff30fdbd23fd38a7)仅取 T5、分词器与 VAE 共 11,890,984,379 字节。合计 18,729,186,304 字节，无 14B DiT。下载须遵守 Goal §1 和上游 [许可](https://github.com/Robbyant/lingbot-world-v2/blob/1895d300d8ac936401689b26389f51cbd36530eb/LICENSE.txt)。不将代码副本、模型和素材放入本仓库。
- [官方启动脚本](https://github.com/Robbyant/lingbot-world-v2/blob/1895d300d8ac936401689b26389f51cbd36530eb/run_fast.sh) 1.3B 设两进程，14B 八进程。文档另有四卡示例。[命令行](https://github.com/Robbyant/lingbot-world-v2/blob/1895d300d8ac936401689b26389f51cbd36530eb/generate.py#L96-L99)块长 4，直接调用生成函数有不同默认值。图像 2894×5145，姿态与内参各 269 行。请求 361 帧时由[面积、可用姿态、步幅和整块规则](https://github.com/Robbyant/lingbot-world-v2/blob/1895d300d8ac936401689b26389f51cbd36530eb/wan/image2video.py#L606-L633)推得 464×832、269 帧、68 个潜时间位置和 17 块。只在固定输入上成立。不能标为 361 帧实测。若更换路径导致取整后镜头插值跨度改变，须核对实际时钟。
- [自注意力 K/V](https://github.com/Robbyant/lingbot-world-v2/blob/1895d300d8ac936401689b26389f51cbd36530eb/wan/image2video.py#L748-L762) 的 BF16 单卡 30 层静态下界约 4.66 GiB，未计权重、激活、跨注意力、解码与分配器。双卡共享服务器上的总峰值及兼容性需要实测。单卡无序列并行属于移植验证，单列与发布配置的差异。不得为准入而改精度、缩短科学上下文或改动 HY 环境。

## 接入的验收顺序

1. 独立目录与依赖。校验哈希、分片映射、实际加载键集合与精度。[上游加载器](https://github.com/Robbyant/lingbot-world-v2/blob/1895d300d8ac936401689b26389f51cbd36530eb/wan/image2video.py#L132-L155)允许缺键警告，LECS 遇缺失或意外键停止。
2. 固定公开图像、相机、提示、采样时序与种子。先跑完整精度的短工程检查，再在同一独立版本跑完整样例。核验请求与实际尺寸、原始潜码及解码结果、运行失败和峰值。短检查不计正式数据。固定不同长度会改变随机数消耗，短例不能代替完整复演。
3. 固定同样输入复跑原生与只读挂钩。逐步检查实际缓存读写、驱逐和原生输出。先测原生重复性，位级不一致须定位并记录，不能自行放宽标准。确认同一来源下的机制差异后，独立冻结跨主干实验。推理可用、接口保真和科研结论分开验收。无需重训论文模型。

```bash
python -B -m scripts.check_lingbot_v2 "$LINGBOT_SOURCE"
python -B -m scripts.check_lingbot_v2 "$LINGBOT_SOURCE" --weights "$LINGBOT_ROOT"
python -B -m unittest discover -s tests -p 'test_lingbot_v2.py' -v
```

第二条检查本地 transformers/ 与 assets/，仅在资产就绪后执行。脚本不联网、不执行第三方模型代码。

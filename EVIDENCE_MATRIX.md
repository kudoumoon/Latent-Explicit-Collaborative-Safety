# LECS　显隐协同选型证据表

[进度](GOAL_STATUS.md) · [逐次运行与代码](docs/goal/RUNS.md) · [研究边界与相邻工作](docs/goal/RELATED_WORK.md) · [任务书](LECS_Codex_Goal.md)

**滚动证据版，2026-12-20 16:42 UTC。** 已审查的研究轮次 19 项。E4.38 在解码，E4.50 只获工程预审。E4.47 只完成预审和代码测试，E4.48 有条件预审。这里没有最终审稿结论。

每行实验号链接到报告、协议和数据，判决链接到单独的模拟方法学审查与回应。PASS 表示支持该行限定的解释，PASS-NEGATIVE 表示可采信该负面结论。技术退出 0 与假设通过分开。耗时列为本轮新增 GPU 子进程秒和 CPU 作业墙钟秒。采集中的载入及核验包含在 GPU 子进程内，排队另计。复用资产的历史成本和异常结束见[运行账本](docs/goal/RUNS.md)与[起始记录](docs/goal/intake.md)。

## 1　读得出来吗

| 实验 | 对照和决定性观测 | 允许解释和审查 | GPU / CPU 秒 |
|---|---|---|---:|
| [V3 D02](docs/V3_STATUS.md) | 动作联立、单侧代表点、空闲压缩。在开发面板保住参考穿透检出 64/64，但真穿透漏 8/72，接触识别 24/48。E4.05 另读原深度补回 8/8 | 沿用有边界的显式接口。旧结果，不能代替全场景确认 | 复用 |
| [E4.27](docs/goal/E4_27/report.md) | NoPeWorld 官方 Prediction 头 38/38 逐值对齐。B33 写 48/48，B27 查 192/192，审计 516 个数组。8 个布局复用，4 个补齐 | [PASS](docs/goal/E4_27/review.md) 可追溯绑定，不能从位置推断因果 | 800 / — |
| [E4.28 B](docs/goal/E4_28/report.md) | 等参数早融合比晚融合多对 676/9,888，+6.84 个百分点，95% 区间 [2.13, 11.88]。自由贡献 645。穿透 1,904/2,696，接触 5/96。来源 B33 比位置几何头 +3.92 [−0.20, 8.03] 个百分点 | [PASS](docs/goal/E4_28/review.md) 候选改变读出。直接点距离强制分类也能对 9,232/9,888，未证明独有物理信息 | 0 / 35 |
| [E4.29](docs/goal/E4_29/report.md) | 原动作两噪声。B27 按全潜码误差选对 41/96，相对随机 −0.001428。与八种对照的布局差区间全跨零 | [PASS-NEGATIVE](docs/goal/E4_29/review.md) 停止该池化选样器 | 0 / 32 |
| [E4.32](docs/goal/E4_32/report.md) | 反侧自然历史替换有 27/48 组随噪声翻转，逐噪声最优比组内最优仅多 0.1904% [0.0953%, 0.3272%] | [PASS-NEGATIVE](docs/goal/E4_32/review.md) 上限针对自然反事实和全潜码，未删 KV | 0 / 43 |

E4.28 的 9,888 条是 12 个布局内复用历史的长度探测。V3 实际未决 7,756，含 564 条穿透与 96 条接触。强制三类预测的正确数不能解释为放行动作数。早期 [E4.28 A](docs/E4_27_29.md) 为不同面板，不能与 B 合并。E4.29 的 41/96 和下面 E4.30 的 41/96 测的是不同事件。

## 2　A 和 B 需要怎样的物理标签

| 实验 | 对照和决定性观测 | 允许解释和审查 | GPU / CPU 秒 |
|---|---|---|---:|
| [E4.31](docs/goal/E4_31/report.md) | 48/48 组重访 RGB、深度和材质相同，探测净隙 −0.20 与 +0.02 m。帧间脉冲使 16/96 条命令在采样时刻完全相同仍可穿透 | [PASS-NEGATIVE](docs/goal/E4_31/review.md) 无运动界或额外视角不能保证判真。脉冲为构造反例 | 0 / 68 |
| [E4.35](docs/goal/E4_35/report.md) | 12 个静态标定布局，1,140 次正墙例最大误差 7.09 mm。简单平移加核验有 22 次超差。24 个纹理滑移全获接受，误差 61.29–65.79 mm | [PASS](docs/goal/E4_35/review.md) 限稳定参照的开发标定 | 0 / 90 |
| [E4.36](docs/goal/E4_36/report.md) | 双侧与单侧对照，理想受控翻转各检出 107/124。半像素视差下允许变穿透只检出 42/124，82 未决 | [PASS-NEGATIVE](docs/goal/E4_36/review.md) 暂停从整数视差向生成视频外推 | 0 / 22 |
| [E4.39](docs/goal/E4_39/report.md) | 60 个独立静态标定布局。5,700 正墙例中接受 5,698，有 4 例超过 15 mm，分布于 2 个布局。布局事件率单侧 95% 上界 10.12% | [PASS-NEGATIVE](docs/goal/E4_39/review.md) 单次确认失败，保留 started.once | 0 / 510 |
| [E4.40](experiments/E4_40_codec_pose/design.md) | 依赖 E4.39 成功，未启动 | 依 [E4.39 审查](docs/goal/E4_39/review.md) 禁用。没有观测 | 0 / 0 |
| [E4.41](docs/goal/E4_41/report.md) | 编解码往返只通过 682/1,632 帧。起峰终全可测 52/96 段，全程 0/96。保留拒测 | [PASS-NEGATIVE](docs/goal/E4_41/review.md) 停止此读数器，不补裸峰 | 0 / 36 |

A 的命令安全与生成安全、B 的历史通行与生成后通行均缺两侧可判的真实事件。E4.15 面板 96 个参考命令均允许，危险命令分母为 0。未观测的新增穿透、正常接触损失、虚假通行和虚假阻塞率均未定义。E4.39 的独立性只针对量尺，不能借给生成机制。

## 3　C 的历史利用与干预机会

| 实验 | 对照和决定性观测 | 允许解释和审查 | GPU / CPU 秒 |
|---|---|---|---:|
| [E4.30](docs/goal/E4_30/report.md) | 原生 192，匹配往返 96，往返分类 96/96。自然有墙 1/96、无墙 96/96，同侧排序 41/96 [32.29%, 54.17%]。重复当前帧的全屏误差更低 | [PASS-NEGATIVE](docs/goal/E4_30/review.md) 外观偏差成立，未判穿透 | 2,000.65 / 70 |
| [E4.33](docs/goal/E4_33/report.md) | V3 直接投影有墙多来源名义覆盖均值 0.3519% [0.1677%, 0.5644%]，0/12 布局过门 | [PASS-NEGATIVE](docs/goal/E4_33/review.md) 停止只用保留点选源 | 0 / 11 |
| [E4.34](docs/goal/E4_34/report.md) | 固定前缀换终态 D 为正 91/96 [88.54%, 100%]。换前缀 V 为正 0/96。自然 D+V 为正 41/96。41510 贡献 D 总和 45.23% | [PASS](docs/goal/E4_34/review.md) 限条件模板响应，须检验视频编码解释 | 1,154.88 / 182 |
| [E4.37](docs/goal/E4_37/report.md) | V3 索引回读与固定第 4、8 帧的核验覆盖 49.978% 对 49.198%，差 +0.780 [−1.427, 3.197] 个百分点。少读 39.58%，可访问深度为后者的 6.5 倍 | [PASS](docs/goal/E4_37/review.md) 有比较机会，索引优势未证 | 0 / 18 |
| [E4.38](experiments/E4_38_reread/design.md) | 固定命令、噪声与历史总读取量，原生、indexed、均匀、错列、固定 8、固定 4/8、最近、随机。48 请求 384 臂行是设计数 | [中断](docs/goal/E4_38/interrupted/review.md)与[空队列](docs/goal/E4_38/queue1/review.md)及[迁移](docs/goal/E4_38/migration/review.md)只审技术。V3 [六片](docs/goal/E4_38/generation) 306 次真实生成已验收，[解码一](docs/goal/E4_38/video/0/record.json) 完成，效果待测 | 5800.71，另中断 38.31 / 5 |
| [E4.42](docs/goal/E4_42/report.md) | 固定末步输入，159/192 配对方向正。统一放大后 0/192 双向总误差改善。等能量逐格非负上界 0.57338% | [PASS](docs/goal/E4_42/review.md) 停止同预算动作差放大 | 0 / 123 |
| [E4.43](docs/goal/E4_43/report.md) | 条件差 D 平均 +0.004457，均色项 +0.004411。去粗色带、错位置、带内错位和跨布局替换均未过完整条件 | [PASS-NEGATIVE](docs/goal/E4_43/review.md) 未证明细节级调用 | 0 / 99 |
| [E4.44](docs/goal/E4_44/report.md) | 固定相同无墙未来，不用 DiT，D 正 V 负 48/48。D +.003218 [.002777,.003691]，自然绝对差均值只有其 3.42% | [PASS](docs/goal/E4_44/review.md)，同号效应不足以判主动检索 | 1,420.43 / 276 |
| [E4.45](docs/goal/E4_45/report.md) | 同视频同坐标去回程凸组合，峰帧不动，逐像素真值上限严格修复 0/95 个原错。块最优局部相对改善 0.3686% | [PASS-NEGATIVE](docs/goal/E4_45/review.md) 关闭该凸融合 | 0 / 121 |
| [E4.46](docs/goal/E4_46/report.md) | 按动作重排一阶项，交互损失相对零预测改善 −11.696% [−16.551%, −7.469%]。分侧缩放上限均值 0.654% [0.008%, 1.921%] | [PASS-NEGATIVE](docs/goal/E4_46/review.md) 关闭规定的重排，不能给总体上限 | 0 / 132 |
| [E4.47](experiments/E4_47_switch_bound/design.md) | 八臂固定、二臂固定、按历史、按噪声和逐请求的选择空间，另有固定地址门 | [预审 GO](docs/goal/E4_47/preflight.md)，依赖 E4.38 及其审核 | 尚未运行 |
| [E4.48](experiments/E4_48_read_value/design.md) | 同历史同噪声下，B33 与原生 B27 的关系能否决定要不要回读 | [条件预审 GO](docs/goal/E4_48/preflight.md)，须先过 E4.47 的噪声门 | 尚未运行 |
| [E4.49](docs/goal/E4_49/report.md) | 仅输出填色，四种方法均改正 95/95 原错，无新增。名义投影局部差 .033592 [.028044, .038926]，平均接缝误差增至 33.59 倍。额外深度与逐帧姿态 | [PASS](docs/goal/E4_49/review.md)，只支持指标反证 | 0 / 341 |
| [E4.50](experiments/E4_50_write_order/design.md) | 旧测量与新推演共同写入、单向依赖、独立写入、只读测量及三个输出对照 | [仅工程预审](docs/goal/E4_50/preflight.md)，首项[生成](docs/goal/E4_50/pilot/write/0/record.json)反序一致，待解码 | 436.97 / 0 |

除特别注明，区间为按布局配对的 95% 百分位区间。41501–41512 是同一批开发样本。噪声只生成了 24 份，重复使用它们不增加独立布局。没有用这些区间证明总体等效或经过多重试验校正的发现。

## 4　如何复算

在完整克隆的研究分支根目录执行。公开入口只读文件、重做散列核对与关键归约。它不触发 GPU 采集、训练、重开留出或重建所有像素。

```bash
export PYTHONPATH="$PWD/src:$PWD:$PWD/E4 v1"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=""
python -B scripts/check_goal_archive.py --table | cmp - docs/goal/RUNS.md
python -B -m scripts.replay_goal
python -B -m unittest discover -s tests -v
```

- E4.27 的载入与原始拼接、E4.28–29 的预测及增量分别由 [check_e427_join](scripts/check_e427_join.py) 和 [check_e428_29](scripts/check_e428_29.py) 完成。对 E4.27 全部数组的校验需传入服务器归档目录。
- E4.30–37、39、41 从逐片、布局、四格、标定和覆盖记录复算关键统计。E4.39 只读试验已存的 scores.jsonl。E4.42、43、45、46 分别从方向对、空间分解、时间对、RGB 内积复算。各轮的真实像素读法见相应报告。
- 在服务器 E4 v2 主工作树另执行 `python -B scripts/check_goal_archive.py --server`。未对外公开模型权重、私有视频或数组。账本校验不能替代论文主张的独立复现。

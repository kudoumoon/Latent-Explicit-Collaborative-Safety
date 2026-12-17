# E4 动态开发数据准入检查

截至 2026-12-17。仅核对项目现有目录、已获得的训练记录和下列公开说明。没有读取评测集回放、下载新的数据集或代表任何人接受协议。下表的“未确认”仅限本次核对。

| 来源 | 核实到的内容 | 仍缺什么 |
|---|---|---|
| [NoPeBench 训练清单](https://huggingface.co/datasets/PeterDAI/NoPeBench/tree/2decedadf621c419b1ca7edb335a6aa83fc7ed5b/manifest) | E4.17 已取得 44 条相机记录及配套静态地图。轨迹档有观察者的位置、朝向、运动指令与地面高度 | 所检查的记录没有能独立核查离视动态物体未来的逐时刻轨迹。Task 3 案例不转作开发 |
| [Aria Digital Twin](https://facebookresearch.github.io/projectaria_tools/docs/open_datasets/aria_digital_twin_dataset) | [数据字段](https://facebookresearch.github.io/projectaria_tools/docs/open_datasets/aria_digital_twin_dataset/data_format)包含深度、对象框及姿态。可优先核验运动捕捉时钟、物体形状与遮挡 | [获取流程](https://facebookresearch.github.io/projectaria_tools/docs/open_datasets/aria_digital_twin_dataset/dataset_download)涉及账号与协议。仅两个采集空间，不能单独支撑广泛跨场景结论。人手持物体可能随佩戴者运动 |
| [Oxford Multimotion Dataset](https://robotic-esp.com/datasets/omd/) | 有多物体运动捕捉与相机标定，可用于核对刚体运动 | 官方页面提示数据迁移期间暂不可取。独立碰撞体和有效离视窗口仍需核实 |
| [Dynamic Replica](https://github.com/facebookresearch/dynamic_stereo/blob/main/README.md) | 官方列出相机、深度与掩码，并说明获取流程 | 由可见掩码无法恢复离视后的真实实体轨迹，未确认发布完整动态碰撞体及连续轨迹 |
| [Kubric MOVi-E](https://github.com/google-research/kubric/blob/main/challenges/movi/README.md) | 可用于动态目标和相机投影的合成诊断 | 短时落体与外围移动相机不代表具身安全动作。不能将相机外观变化直接当身体碰撞监督 |

## 任一新来源的第一道检查

1. 记录允许用途、切分、版本、摘要和统一时间单位。只取独立开发样本。数据标识和路径不得编码目标类别并进入模型。
2. 核对相机坐标、畸变、深度量纲、位姿时钟、实体轨迹和碰撞体。先按记录原时刻重投影并报告误差，超出事前容差则保留失败。标注深度与 RGB 推断深度分开比较。
3. 确认目标是否会响应候选。若会响应，必须能独立复放每个动作，或将该记录标成仅可研究历史关联。不能用一段实际未来给所有交互动作判真。
4. 推理端冻结在最后真实观测。评估端核实整个相关实体在两条候选期间均不入锥。若只核实了测量点，沿用 [E4.19](https://github.com/kudoumoon/Latent-Explicit-Collaborative-Safety/blob/a0080f18e56ef8f7e0af46e9f033d3be611055e7/outputs/E4_19_frustum/run_20261217_123323_730057/report.md) 的点级边界。保留接触、同样安全、同样危险、观测不足和不可辨分叉。
5. 先固定意图与可接受时序。对同一快照的一组动作，比较一次历史预测与重复动作查询。若有效历史线索没有改变所选动作的余地，停止该组 GPU 试验。仅有一条自然记录时，不能把每个视频的唯一哈希当作预测未来的依据。

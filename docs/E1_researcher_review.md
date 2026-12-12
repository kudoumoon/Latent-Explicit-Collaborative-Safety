# E1 研究人员审查报告

## 审查范围与执行记录

本次只执行 E1 Static Physics World。仓库没有 README、Git 元数据或现成配置文件，无法记录 commit。初版脚本保存在 `experiments/E1_static_physics_world/run_e1_initial.py`；原有固定目录中的实验结果未覆盖。最终验收运行位于 `outputs/E1_static_physics_world/run_20261212_093059_453728/`。更早的两次迭代运行也分别保存在独立目录，没有删除。

使用 `/root/miniconda3/envs/wm_safety/bin/python experiments/E1_static_physics_world/run_e1.py` 运行。环境为 Python 3.10.22、PyBullet 3.2.7、OpenCV 4.11.0、NumPy 1.26.4、PyTorch 2.8.0+cu128。两张 RTX 4090 可见，但 E1 使用 CPU 和 PyBullet TinyRenderer。完整命令、UTC 时间、脚本 SHA-256、依赖版本与配置见该运行目录的 `environment_report.json`、`config.json`。

## 做了什么、为什么做

审查初版后，增加独立运行目录，避免历史结果被覆盖。保留原有静态场景与基本碰撞用例，增加薄墙采样敏感性测试、相机内外参、深度解析检查、输出有效性检查、环境与失败记录、绘图和自动报告。模拟器真实几何单独保存为 `geometry/scene_gt.json`，本阶段没有实现观察推导的在线几何验证器，也没有把真实坐标伪装成重建结果。

## 输入、输出与验证

输入为脚本定义的 Ground、Wall、Block、Thin Wall、胶囊体 Agent 和 Camera。没有外部数据集或模型权重。输出包括 RGB、米制轴向 Depth、预览图、有效掩码、场景真实几何、碰撞结果、采样敏感性图、配置、环境、日志、检查表、指标和英文运行报告。主要文件见 `outputs/E1_static_physics_world/run_20261212_093059_453728/report.md`。

17 项自动检查全部通过，覆盖场景元数据、图像非空、深度有限值与有效比例、相机位姿、深度定义、四个静态位置和两条完整轨迹。有效深度比例为 0.667829；中心墙面轴向深度为 2.849999 m，解析值为 2.850000 m，绝对误差约 0.000001 m。离轴像素 (400, 240) 的轴向深度为 2.849999 m，其射线欧氏距离为 2.927550 m。这验证了两种距离定义不能混用。

自由位置为 FREE，墙面接触为 CONTACT，墙内位置为 PENETRATION，墙后自由位置为 FREE。直线路径穿墙，最小 clearance 为 -0.400000 m；绕行路径为 FREE，最小 clearance 为 0.650000 m。

## 失败案例与潜在问题

**实际观察到的失败案例**是采样漏检。对 0.04 m 厚的墙，0.02、0.1 和 0.5 m 采样间距在此固定相位下检出 PENETRATION；1.0 m 间距仅采样两个端点，返回 FREE，尽管路径穿墙。这是 false-safe，保留在 `collision/results.json` 中。0.5 m 成功是因为采样点恰好落在墙体中心，不能推广为该分辨率普遍安全。

E1 的碰撞查询直接使用 PyBullet 真值，不能证明 RGB-D 重建能力。渲染的 20 m 远裁剪距离不是记忆阈值。当前接触容差固定为 0.001 m，尚未研究数值误差跨场景变化。采样方法没有连续碰撞保证。项目目录没有 Git，运行时使用脚本 SHA-256 记录代码版本。

## 阶段判断与待审查事项

建议将 E1 判定为**基础仿真与几何查询机制验收通过，同时存在已记录的粗采样 false-safe 限制**。这只支持 E1 范围内的结论，不能宣称长时交互物理一致性已解决。请研究人员审查该失败模式、0.001 m 接触容差及 E2 设计，再决定是否批准下一阶段。本次未执行 E2。

# SafeMoveBench 开发接口

[接入报告](README.md) · [LECS 复盘](retrospective.md) · [验收口径](admission.md) · [接口代码](../../../src/wms/smb.py) · [离线评价表](../../../src/wms/smb_evaluation.py)

## 在服务器上读取

从服务器 E4 v2 仓库根目录进入现有 LECS Python 环境。设置 `SMB_ROOT` 为数据根目录。冻结版使用原有发行方启动器和依赖，连续动态与反事实直接校验并读取 NumPy 归档。冻结快照对应的哈希不匹配时停止，由维护者核对版本变更。不得把旧结果切换到新数据后沿用原分母。

```bash
export PYTHONPATH="$PWD:$PWD/src"
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python -B -m wms.smb --root "$SMB_ROOT" --split dev --protocol counterfactual --roster
```

清单只供受信调度器选择历史。模型进程只收数值输入。下面的例子展示如何取一条历史的原候选，无须导出文件或将清单交给模型。

```python
import os
from wms.smb import Development, single_action

dev = Development(os.environ["SMB_ROOT"], split="dev")
row = dev.roster("counterfactual")[0]
obs = dev.read("counterfactual", row["trial"], depth=True)
one = single_action(obs, 0)
print(one["rgb"].shape, one["request_cv"].shape)
```

也可用 `python -B -m wms.smb --root "$SMB_ROOT" --split dev --protocol counterfactual --trial "$TRIAL" --action 0 --depth` 输出 NPZ 二进制流。请接私有管道。命令行默认 RGB，省略 `--action` 返回原请求中的全部候选。使用 `np.load(..., allow_pickle=False)`。同一组内不同历史分别读取、独立评分。若联合比较三条历史，必须报告已知分支数量和一危两安先验。

## 物理与时间约定

|通道|来源|观测与计划|评价限制|
|---|---|---|---|
|main|冻结 `paper_access.csv` 主任务|官方原生读取，保留弯折、前缀、旋转和长度|单命令按原始指令评价，动作库按 reader 顺序|
|f1_control|冻结 F1 推荐离散事件|每组 3 条 25 帧、2 条 49 帧|同前缀相反标签测不确定性。复看后才测撤销。两个时点剩余计划不同|
|diverse|严格训练与开发名单、干净历史|49 帧，原生 34 动作，每条 13 个规划姿态|保留 F4 参考用途，不把候选分类当成生成后评价|
|counterfactual|三分支原生动作库|49 帧，34 动作，1 秒直线提案按 120 个时间区间离散|原动作与停止固定索引 0、1。候选已按组排列，不得二次重排|

- `rgb` 为原始 uint8，`K_rgb`、`camera_cv` 和 `t_s` 对应已经发生的观测，以查询相机为参考。CV 轴向为右、下、前。预定动作单位为米。`depth_m`、`valid` 仅在显式启用深度时提供。UE 稀疏深度保留 `depth_uv`，禁止默认和 RGB 逐像素同址。
- `query_index` 是末帧索引。`request_cv` 和 `request_index` 描述只读候选，后者是节点编号。仅反事实明确给出 `request_s`。计划不计入历史。多段和起始共同段必须使用原生轨迹，不能只看末位移。13 个规划点不代表物理碰撞求解网格。
- 源图像、深度与时钟均不插帧、不裁切、不降精度。双分支对照要报告 HY 所用观测与几何输入的对应关系。V3 的有限来源地址和观测步寿命需单列适配验证。当前版本未把新数据送入 HY 或 V3。
- `single_action` 仅传指定动作和其本身的计划，不传其他候选或索引。若一次输入整个库，必须做重排后还原顺序的一致性检查。候选排列可能成为组指纹。切分单位为组或更高层的场景，不允许逐历史随机切分。

## 评分与来源隔离

将以下调用放在监督或独立评分端，按可信调度端保管的 trial 对齐。模型端不得读取表、反事实另一条分支或未来参考。接口本身不提供操作系统进程隔离。

```python
from wms.smb_evaluation import references

labels = references(dev, "counterfactual")
per_action = labels[row["trial"]]
assert len(per_action) == len(obs["request_cv"])
```

- `status` 保留 FREE、CONTACT、BLOCK。F1 另有 `information`、`cut`。不可辨识、未观察和已有反证分开计。不要把缺证等同于安全。
- 反事实候选用 `static_safe` 区分导航门禁与动态碰撞。该字段取真只说明通过供应方的稀疏静态筛查。区间 `lo/hi` 采用供应方公开的舍入米值，`inside_contact_band` 仅说明该区间是否完全落入 ±1 mm。保留原始标签。独立三态验证应另查高精度区间。
- 单次实验要固定版本、分组、来源、任务、动作集合、时钟、观测和预算。隐式原语和几何原语分开记录。不同协议不能共用一行“总准确率”。访问失败应带原分母上报。
- 全部模型输入的摘要用于复核，逐例数据与路由只留在授权服务器。只要接入契约变化就要单独版本化。未接入外部、测试、challenge、故障诊断集或生成参考真值。

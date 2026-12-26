# E4.67-C8-H　独立评审和复核记录

[主报告](report.md) · [预注册](preflight.md) · [空闲覆盖](coverage.md) · [动态对照](dynamic.md) · [运行指纹](runs.csv)

**判决。** H1、H2 通过开发集诊断审核。H3 有条件通过，限定为同姿复看下事件信息的可读性。交叉分析仅用于形成假设。没有新增安全策略获准部署，没有升级 V3。所有计数来自归档或本次实际运行。下列为独立审查意见的摘要，评审未参与对应实现。

|审查|独立检查|限制|
|---|---|---|
|h_pre 事前|要求隔离写入后的 16 帧，区分无复看与反证，按六族隔离，保留单槽、前缀与廉价观测对照。|禁止将物证支持或读出准确率等同于当前决策收益。|
|post_h1|核对 G5 的 5,313 组查询、5,045 次选址、620 次含旧点记录、全部 759 个候选的覆盖和分层结果。另从原生深度、内参、位姿和扫掠独立重建 3 段上的 12 个联合策略未决旧命中。8,675 个动作与旧点配对吻合，138,800 点帧的光轴深度均非正。|仅针对选出的旧点。多帧核验成本更高，附近空间仍可能有其他证据。|
|post_h2|独立重建 336 次旧块选择、1,008 个候选的像素分类与 5,040 次判决，复核解析真值、盲判文件、C4 的 18 份观察摘要和全部 108 个等观测单元。与汇总一致。|有标签的清单先裁剪再用于盲判，属于逻辑隔离。旧块新点与无条件复用旧点各漏 4 个，交集只有 2 个。|
|post_h3|从封存输入矩阵独立用另一加权核方程复算 27,252 个分类分量，最大绝对差 2.74×10⁻¹⁴。核对折、迁移、全部混淆、配对及删族差，6 个交叉子集、4 个配对集和漏例。|除前缀外首选类别一致。前缀分量距 1/3 至多 5.56×10⁻¹⁶，等价解有 196/336 个首选改变。宏召回始终 1/3。保留原分数，不能解释前缀偏好。未重新提取 HY。|
|post_cross|独立核对 10 对共 20 段原始地址、RGB、深度及块外穿透。复算单侧与两侧指标，指出第 7 帧的同块差异及第 8 帧的邻域差异。|10 对来自 4 族，其中 8 对同一侧。两帧局部输入相同并不意味着完整历史相同。|

## 实际执行和失败边界

研究分支 `research/e4-v2`，冻结代码 `4e772afcc66f95bb180c5332392749edb1c45801`。三个独立 tmux 任务均从同一干净提交启动，退出码均为 0，UTC 时间、日志、环境、证据及清单摘要见 [runs.csv](runs.csv)。原始数据、按例判决和敏感路径保留在授权服务器。没有重启留出、改变 HY 参数或精度、使用新 GPU 资源或启动正式训练。

- H1 读 C8-G 的固定选址，沿用 V11 读取器环境和输入摘要。封存逐帧计数后对齐 G5。H2 决策先写入 `dynamic_blind.json`，再关联解析标签。H3 原始 HY 是已存 BF16，解码后池化、归一化及求解使用 FP64。读出用 C5 监督，各折只用训练族归一化。C4 三分类分数先封存，后关联其事件标签。训练与验证均为开发诊断，不涉及独立测试集。
- 本地默认 Python 缺 NumPy，初次专项导入失败。切换至已有虚拟环境后 3 项时间轨迹测试通过。服务端固定依赖及隔离 HOME，专项 14 项、完整 1,012 项均通过，历史结果校验通过。未安装或更改依赖。服务端单线程、禁 CUDA、固定 Python 哈希种子 0。没有参数搜索。
- [recount.py](recount.py) 对封存的预测、物理判决和特征按历史及侧别关联，生成 [cross.json](cross.json)。每对的 wins 表示移近分数减移除分数在移近版本更高，both 要求两个三类首选都正确。[audit_context.py](audit_context.py) 从全帧原始观测核对所有配对与对侧预测，生成 [context.json](context.json)。这是看过结果后的复核，未修改实验或重新拟合。第 7 帧线索因独立审查提出而追加验证。原始配对版本也存于服务器收件目录。

## 核验

在服务器 E4 v2 仓库根目录和已登记环境中执行。以下命令不写入封存目录。完整依赖、命令、硬件及 UTC 已保存于每个运行目录。原始启动器绑定既有目录，禁止直接重放覆盖。外部读者可从仓库中的汇总直接核对图表，逐例复算须有项目归档权限。

```bash
set -euo pipefail
D=docs/goal/E4_67C8H
O=outputs/E4_67C8H_validity
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH="$PWD:$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
tail -n +2 "$D/runs.csv" | while IFS=, read -r task run rev start end rc log env file proof manifest device
do
    test "$rc" = 0
    test "$(cat "$O/$run/commit")" = "$rev"
    echo "$manifest  $O/$run/manifest.sha256" | sha256sum --check --quiet
    (cd "$O/$run" && sha256sum --check --quiet manifest.sha256)
    sha256sum --check --quiet "$O/$run/inputs.sha256"
    cmp "$O/$run/$file" "$D/$file"
done
python -B "$D/recount.py" "$O" | cmp - "$D/cross.json"
python -B "$D/audit_context.py" "$O" | cmp - "$D/context.json"
python -B "$D/plot.py" | cmp - "$D/response.svg"
sha256sum --check --quiet docs/results.sha256
```

回归使用既有项目测试环境及只读资源绑定，入口为 `python -B -m unittest discover -s tests -p 'test_e467c8h*.py' -v` 和 `python -B -m unittest discover -s tests -v`。测试环境脚本及输出摘要分别为 `eb50d1c3c467cdc3e845f64ee041b5fc5db8de1641a96c5ab3028396d1b54197` 和 `ef8fd9b2874be1b7997f769dda78c03f4c2afcdb343fa7130ef32fc1a5a75fae`。

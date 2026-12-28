# C24 运行与复核

## 公开材料

在研究分支根目录运行 `python3 -B docs/goal/E4_67C24/verify.py`。只需标准库。它检查公开文件的完整性、每次回执与结果的对应关系、账本、分母和预算。逐行复算需要有权限的服务器原始资料。文件哈希能检查拷贝错误，不能代替独立重跑。

[运行表](runs.csv) 给出 UTC、提交、设备和文件哈希。[命令表](commands.tsv) 中每行的模块前缀是 `experiments.E4_67C24_reader`。OUT 是每次独占的新目录，ROOT 是含 outputs 的研究根。C14/cu27field1 等记法指向该阶段相应任务登记的 run 文件。各回执在原始 done.json 上另加了 checkpoints 字段，列出 training.json 中保存的各权重哈希。精确复跑按各自提交建独立工作树，避免后续文件变化。大张量、逐例数据、脚本运行环境路径、权重和日志留在项目服务器。

## 使用已训练的模型

在 songping 的 E4 v2 研究工作树根目录使用 Bash 和项目已有 HY Python。环境为 Python 3.10.12、PyTorch 2.8.0、NumPy 1.26.4、SciPy 1.15.3。下例仅做 CPU 推理。所有历史和动作编号从零开始。禁止把假设动作写回历史。

```bash
set -eu
export PYTHONPATH="$PWD:$PWD/src:$PWD/E4 v1" PYTHONDONTWRITEBYTECODE=1
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY=python
R="$PWD"
I="$(cd ../workspace/incoming && pwd)"
Z="$I/e467c24_20261229"
A=$(cat "$Z/jobs/c24a1/run")
D=$(cat "$Z/jobs/c24d1/run")
CACHE=$(cat "$Z/jobs/c24export1/run")
F=$(cat "$I/e467c14_20261227/jobs/cu27field1/run")
B=$(cat "$I/e467c15_20261227/jobs/cv27tokens2/run")
P=experiments.E4_67C24_reader
pin() {
    awk -F, -v id="$1" '$1 == id {print $NF}' docs/goal/E4_67C24/runs.csv
}
"$PY" -B -m "$P.serve" cf --model "$A" --bank "$B" --field "$F" --history 1 --action 33
"$PY" -B -m "$P.serve" cf --model "$A" --bank "$B" --field "$F" --history 1 \
    --dxz 0 1.1220257588257492 --calibration "$D" --cal-pin "$(pin c24d1)"
for task in c24b1 c24e1
do
    "$PY" -B -m "$P.serve" v11 --model "$(cat "$Z/jobs/$task/run")" \
        --cache "$CACHE" --pin "$(pin "$task")" --history 0 --action 2
done
```

CF 用原始动作编号或世界坐标中的水平位移。V11 仅支持已封存的非停止动作。返回风险、预警和此前地址均已核验但未命中时的提名序列。初始分随地址返回，不等于后续条件分。若收到不可观测的回复，使用 [Review](../../../experiments/E4_67C24_reader/review.py) 的 request 和 accept 逐次调用。证据是否仍适用由显式机制判断。入口不下发动作，也不直接修改历史。C5 使用六份折外 H 权重，不能把任意一折当作全部场景的部署权重。

## 核对一组真实配对

接上方环境，下列命令只读折外风险、物理回复和候选判决。三列依次为 0.4、0.6、0.8 米。49 到 55 为同一布局的全部七种状态。

```bash
"$PY" -B - "$(cat "$Z/jobs/c24c1/run")" <<'PY'
import numpy as np,sys
from pathlib import Path
folder = Path(sys.argv[1])
p,d,y = [np.load(folder/(key+'.npz'),allow_pickle=False) for key in ('predictions','decisions','private')]
for i in range(49,56):
    a=int(d['H_plan'][0,i]); side,idx=divmod(a,9)
    print(i, y['event'][i], 'chosen',side, y['ids'][i,side,idx],d['H_reply'][0,i].astype(int))
    for j in range(2):
        print(j, y['y'][i,j],p['H_risk'][i,j].round(6), y['base'][i,j], d['H_verdict'][0,i,j])
PY
```

## 训练复现

C24 各次训练的精确启动脚本、参数和运行日志分别保存在相应输出目录的 launch.sh、config、log。该脚本依赖当次任务目录，禁止对原目录原地重跑。使用新的唯一输出目录，先核对输入与环境，若需 CUDA 由项目调度器分配单卡。CUDA 确定性配置为 `CUBLAS_WORKSPACE_CONFIG=:4096:8`，禁 TF32，固定种子 2401，训练和推理均用 FP64。GPU 为 RTX 5880 Ada，CPU 为 EPYC 9124。训练前后的检查包含权重重载、输入哈希和候选交换。未重跑主干，原始 HY 在采集时的精度和已有空间采样限制仍然存在。时间、硬件和序列化元数据可能改变新回执的哈希。

下列为核心模块调用，先设置上方环境与新的输出目录。原作业 A、B、D、E 由调度器分配 GPU 1，C 和原生导出使用 CPU。示例的模型训练命令需在获得该作业的单卡环境里执行。B 与 E 使用同一已封存的缓存。D 引用原 A 的固定回执。

```bash
CF="$R/outputs/E4_67C22_segment/run_20261228_131647_135236"
M="$R/outputs/E4_67C11_value/run_20261227_083040_029381"
OLD="$R/outputs/E4_67C17_intent"
T="$OLD/run_20261228_060936_274254"
U="$R/outputs/E4_67C23_relation/run_20261228_153203_735631"
V="$R/outputs/E4_67C16_value/run_20261228_050405_204519"
W="$OLD/run_20261228_054833_927269"
"$PY" -B -m "$P.dynamic" "$OUT_A" cuda "$CF" "$F" "$B" "$M" "$T" "$U"
"$PY" -B -m "$P.multi" "$OUT_EXPORT" "$R" export
"$PY" -B -m "$P.controlled" "$OUT_C" "$R/outputs" "$V" "$W"
"$PY" -B -m "$P.calibrate" "$OUT_D" cuda "$CF" "$F" "$B" "$M" "$T" "$A"
"$PY" -B -m "$P.multi" "$OUT_B" "$R" cuda "$CACHE" "$(pin c24export1)"
"$PY" -B -m "$P.share" "$OUT_E" "$R" cuda "$CACHE" "$(pin c24export1)"
```

专项回归用 `python -B -m unittest discover -s tests -p 'test_c24*.py' -v`。全量回归沿用 C23 的 HY、NoPeWorld、离线绑定和独立测试输出目录，运行 `python -B -m unittest discover -s tests -v` 和 `sha256sum --check --quiet docs/results.sha256`。运行材料另存于上方 Z 的 backup 子目录，和主输出位于同台服务器，未做跨机权重备份。

## 复算 B 与 E 的队列交换

接 CPU 环境运行以下命令，使用两个原始运行的盲预测与评分后结果。比较四种队列与三种首址的交叉命中，打印结果对应 [compared.json](compared.json)。

```bash
"$PY" -B docs/goal/E4_67C24/compare.py "$(cat "$Z/jobs/c24b1/run")" "$(cat "$Z/jobs/c24e1/run")"
```

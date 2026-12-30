# E4.68-K　复现与独立审查

[结论及反例](README.md) · [12 个运行目录的版本、时间、退出码与散列](results/runs.json) · [研究代码](../../../experiments/E4_68K_relations/)

## 范围与输入

2026-12-30 UTC。F3_13_joint_v2 只使用 train。13 个母场景各 3 史，每史 1 个原指令、1 个停止、32 个扩展动作。全部 1,326 条纳入。345 条穿透分为固定独有 249、活动独有 54、双源 42。物理标签采用 J 的整程归属，阈值沿用穿透超过 1 毫米。原指令只有 13 个危险和 26 个自由。危险与报警的交集不能解释为执行拒绝。4 个接触不足以外推正常接触行为。

母组零基序号模 4 分折，三史同折，种子 6801、6802、6803。每段统一复用 4 个深度块，共 156 次历史块读取、66,924 个非中心深度位置。物理预算一致，未测实时延迟。HY 的 B9、B21、B33 使用原始缓存，重放冻结的同折 G4 与对应器，提取帧 0、24、36、44、48 的局部表征。并未对 HY 主干重新训练。复核中心的帧为 36、42、48，时间交集中的旧中心只有 36，可对其写入或留存作分段撤回标记。其余未匹配部分不外推。

环境为 Linux，Python 3.10.12，NumPy 1.26.4，SciPy 1.15.3，PyTorch 2.8.0，GPU 1 为 NVIDIA RTX 5880 Ada Generation。五个使用 GPU 的任务窗口共 184 秒，含初始化、测试、等待和失败。张量重放与局部提名训练使用 CUDA，联合分布及分歧逻辑回归使用 CPU 双精度优化。原始时序、依赖清单、每次启动脚本与训练轨迹、局部特征、逐例结果保留在服务器，公开文件只有汇总与散列。

<details>
<summary>完整复核命令、依赖与查询样例</summary>


在研究分支根目录，公开检查只依赖 Python 标准库。私有检查另需 NumPy 与原始封存副本。

```bash
A=docs/goal/E4_68K
sha256sum --check --quiet "$A/public.sha256"
python3 -I -B "$A/verify.py"
python -I -B "$A/private.py" "$BACKUP"
```

私有副本布局为 `$BACKUP/<任务号>/files/`。公开脚本校验分折、归档依赖、结果汇总及父组得失。私有脚本重算全部文件散列、三轮预警指标、联合命中和 1,326 份查询的来源、存储和更新范围，同时复核原指令 34 与历史 0、1 的动作 12。没有私有数据时只能完成公开检查。

| 变量 | 输入任务或产物 |
|---|---|
| PREP、CAP、TARGET | f68prep1、f68cap2 的目录及 f68targ1/targets.npz |
| MAP、G4 | g68align1、g68map1 |
| TILES、H5 | h68tiles1、h68update1 |
| OWN、CHAIN | j68own1、j68chain1 |
| FIELD、FIT、AUDIT | k68field2、k68fit1、k68audit1 |
| COMBINE、FINAL、DISPUTE | k68combine1、k68final1、k68dispute1 |

项目环境加载原项目路径和资产，各输入变量指向表中已核验的目录或文件。下列每个输出变量 NEW_* 都是预先建立的独立空目录。原始运行的精确代码版本见清单中的 commit。下列命令分项复现并以原封存上游作为输入，不覆盖实验。每一环都锁定上游回执，新的硬件或运行版本可能改变散列。不能以跳过断言的方式接续。

```bash
export PYTHONPATH=".:src:E4 v1:$PYTHONPATH"
export PYTHONHASHSEED=0 CUBLAS_WORKSPACE_CONFIG=:4096:8 OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
P=experiments.E4_68K_relations
python -B -m "$P.extract" "$NEW_FIELD" "$PREP" "$CAP" "$MAP" "$G4" "$TILES"
python -B -m "$P.fit" "$NEW_FIT" "$FIELD" "$TARGET" "$OWN" "$H5"
python -B -m "$P.audit" "$NEW_AUDIT" "$PREP" "$TARGET" "$G4" "$H5" "$OWN" "$CHAIN" "$FIELD" "$FIT"
python -B -m "$P.complement" "$NEW_COMBINE" "$FIELD" "$TARGET" "$OWN" "$H5" "$FIT"
python -B -m "$P.final" "$NEW_FINAL" "$PREP" "$TARGET" "$H5" "$FIELD" "$FIT" "$AUDIT" "$COMBINE"
python -B -m "$P.dispute" "$NEW_DISPUTE" "$PREP" "$TARGET" "$OWN" "$H5" "$FIELD" "$FIT" "$AUDIT" "$COMBINE" "$FINAL"
python -B -m "$P.packet" "$NEW_PACKETS" "$PREP" "$H5" "$FIELD" "$FIT" "$DISPUTE" "$AUDIT"
python -B -m unittest discover -s tests -p 'test_e468k*.py' -v
python -B -m unittest discover -s tests -v
sha256sum --check --quiet docs/results.sha256
```

最后一次全仓回归 2,369 项通过，K 专项 20 项通过。归档复核命令和完整运行入口随各次运行分别保留。研究者可以在 Python 中只查询一个开发动作。

```python
from os import environ
from experiments.E4_68K_relations.packet import Packet

reader = Packet(*(environ[k] for k in ("PREP", "H5", "FIELD", "FIT", "DISPUTE")))
row = reader.query(34, 0)
print(row["forecast"], row["nominations"][0], row["storage"]["cover_keep"])
```

`Packet` 依赖已封存的开发动作、K1 同折局部场、K2 固定边际和 H5 预测缓存。K2 活动分量与联合表按系数重建，经缓存检查误差。K5 读取双分数拟合参数，未触发补警资格的记录不返回条件分数。输入不需要目标标签。原 `Ledger.query` 中的 risk 是 K2 冻结提名版分数。新接口将它标为 k2_recorded，forecast.warning 才是仅补策略的离线预警。内存记录按 16 位地址加四个 float32 计，写 72 字节、留 36 字节只统计点记录，未计模型、缓存、索引、位掩码或整套推理开销。

</details>

## 失败、反方意见与审查结论

1. k68field1 采用三史小批重放，在完成第 0 折后未通过 G4 数值断言，退出 1。首次失败前未输出失败项的误差，不能回填。k68field2 使用原完整外折批量，维持原容差，检查报警并提前打印误差。12 个外折与种子组合的原分数和地址误差全部为零。其余 11 个作业均正常结束。
2. 独立审查要求保留双源穿透、空间错位和固定参数干预，并分开报告整条动作危险、首触活动物证和实测中心代理。地址软对应和运动的最近投影都不证明物体身份。V4 维护以同一历史的其他 33 个候选选择存储位置，不能宣称未来运动已经发生。留一限制作用于写入选择，公开动作库仍参与上游几何估计。
3. K4 独立复算 20 臂各 4 组结果和 3,978 份种子预测，K2 与 K4 最大分数重建误差分别为 5.14×10⁻⁸ 与 1.68×10⁻⁸ 以内。I8 使用原集成先合并 G4 再加运动修正，逐种子先修正再平均最大会相差约 0.00286。本轮保护使用原集成。边际守恒不能保证带符号总风险的预警守恒。
4. K5 反方要求加入分歧一律不报的对照。独立复核 17 臂各 4 组结果、12 份拟合与 48 组训练预测分区。I8 独警在四个外折各有 0/25、0/23、10/12、12/19 为真警，双向集成分别保留 25、15、0、0 条。K2 独警各有 10/11、0/9、1/5、2/7 为真警，仅补版分别新增 7、0、0、0 条。母场景分布差异是强替代解释。K4 到 K5 也同时改变了门控、训练范围、变量、预测形式和正则相对强度，不能单独归因于训练范围。
5. K5 接口逐条复核 1,326 个唯一键、四个历史提名、复核票、18 项存储字段和 6 个撤回掩码。判断逐位一致，重建的 K2 集成连续分数误差不超过 3.21×10⁻⁸，32 个候补的条件分数误差不超过 3.91×10⁻¹⁰。仅补对原报警的保护由程序保证。新增真警的有效性、原警正确性和未来的误警代价仍需独立检验。
6. 外折不共享训练与测试母组。K4/K5 的内折重拟合运动和两来源模型，G4 只按外折训练，内层仍有样本内偏差。K4 参考 K2 结果，K5 在看到开发集分歧后设计。所有比较均是开发研究。没有使用独立留出，未测试新历史在线推理，也未验证真实通行、误放或动态淘汰收益。

复核结论为记录可重建、统一离线接口可保留，默认替换和安全收益主张暂缓。

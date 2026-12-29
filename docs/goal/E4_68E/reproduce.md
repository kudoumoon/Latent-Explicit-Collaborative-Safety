# E4.68-E · 复现与证据范围

[主报告](README.md) · [审查](audit.md) · [11 项运行](runs.csv) · [命令参数](commands.tsv) · [公开清单](public.sha256) · [F3 附加核查](F3.md)

## 公开复算

在研究分支根目录，用 Python 3.10 及以上的标准库即可执行。原始回执保留字节哈希，公开 CSV 统一 LF。归档核验同时检验 LF 和还原 CRLF 的字节。

```bash
sha256sum --check --quiet docs/goal/E4_68E/public.sha256
python3 -B docs/goal/E4_68E/verify.py
python3 -B docs/goal/E4_68E/verify_static.py
python3 -B docs/goal/E4_68E/verify_live.py
python3 -B docs/goal/E4_68E/verify_update.py
```

- 通用核验检查代码、上游标识、任务参数、清单、训练轨迹和日志摘录。216 个拟合由四组实验分别贡献 108、54、9、45 个。种子重复不增加独立样本数。
- 静态脚本检查单请求触发、按族复核、写回、移除付费证据和优先级交叉。逐址预测未公开，预测误差仅核查分母及数值范围。动态与复用脚本检查时刻、判决、选择、成本和地址映射内的阳性回复，无法重建所有未命中的映射或原始深度。
- 首列反馈脚本从公开的逐请求四态分布重新排序并按族计费，复算 96 对分支和 320 组预算结果。CSV 中编号从 0 起，prefix 为 0、1、2 时长度依次为 0.4、0.6、0.8 米。首列和补齐 32 列使用同一时刻、同一外置深度相机。旧空间状态仍可用。
- [首次评分错误](e68score1.log.txt)及[回归结果](e68test1.log.txt)为原始日志摘录。24 项专项测试包含在 2,085 项完整回归中，旧清单核对通过。工作树中的入口文档和归档脚本另行验证。完整日志含受控路径，仅保存在服务器。

## 在授权环境重跑

运行基线为 22d497721b0686fe66487ff42b12788b4962be7c。用运行表指定提交建立各自新的独立工作树和空输出目录。请勿在已归档目录上执行。GPU 0 与 1 为 NVIDIA RTX 5880 Ada，单卡作业历时合计分别为 152、410 秒，包含启动和专项测试。原环境 Python 3.10.12、PyTorch 2.8.0、NumPy 1.26.4、SciPy 1.15.3。复用 BF16 隐藏状态，训练 FP64 读出，24 轮取末轮。最大 reserved 字节为 E1 2,837,446,656，E2 1,654,652,928，E3 1,778,384,896，E4 1,476,395,008。

```bash
export PYTHONPATH="$PWD:$PWD/src:$PWD/E4 v1"
export NUMPY_MADVISE_HUGEPAGE=0 PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
export CUBLAS_WORKSPACE_CONFIG=:4096:8
python -B -m unittest discover -s tests -p 'test_e468e*.py' -v
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -B -m unittest discover -s tests -v
sha256sum --check --quiet docs/results.sha256
```

- 每个非 test 任务使用 `python -B -m experiments.E4_68E_foresight.<module> <arguments>`。用 [commands.tsv](commands.tsv) 展开参数，逐个引用含空格的路径。OUT 为新目录，ROOT 为持有 outputs 的受控主研究树。C18、C21、C22、C25、C26 指 E4.67 对应阶段的运行表，C18/E2 和 E3 指其子目录。C、D 指 E4.68 对应阶段。斜线后的任务号及本轮 e68 任务号均指运行表中的原始 run 目录。哈希为相应 done.json 的校验值。新产物另记哈希与依赖，保留原件。
- learn 从 A 的冻结采集、C25 和 C26 输入训练，三种子各六方案六折，每批 20 史。score 和 writeback 各自载入已封存预测。首次评分未取得结果，不作为正常复现步骤。writeback 的依赖为当时版本的 score.load 和 predictions。评分修复没有改变这两个函数。
- live 配准 108 个 C18 原始 B33 历史与 C22 回放。future 与 update 分别独立依赖这份同源输入和物理回执，每批 32 个候选，均按 36 史一族外推。更新模型不会把其他分支的观测作为输入。share 单独依赖 [V11 配置](e68share1.config.json) 和 C 的 c68trans1，三个训练方案、每批 4 史。训练使用各自原始资产及白名单，未读取新留出。完整回归沿用历史重任务所需的本地离线绑定。
- 原始目录为服务器研究树的 `outputs/E4_68E_foresight/<run>`。任务索引为 `../workspace/incoming/e468e_20261229/jobs/<task>/run`，同机副本及逐件哈希在该批次的 `backup/<task>/`。逐目录核验原件与副本，二者不防同盘损失。受控数据、完整日志、原始神经表征、权重和反事实数组未上传到 GitHub。F3 只做接收核查，独立于本表的训练和回放。

# C14 · 运行、审查与复核

研究分支 research/e4-v2。运行日期为 UTC 2026-12-27，北京时间 12 月 28 日。基础提交 f428613，最后实验代码 2f26f2639a60d10364fa3a8216764b700015fe81。21 个独立作业，20 个成功，1 个失败。实验运行均在服务器独立快照和新建目录，未改 V3、旧模型、数据或已封存的输入。每个工作进程单线程 BLAS，提取和部分拟合最多 4 个进程。Python 3.10.12，NumPy 1.26.4，SciPy 1.15.3，AMD EPYC 9124。复用已有 HY 抓取，不更新 HY 或重新生成视频，不申请 GPU。学习与几何数值计算使用 FP64，输入按原档案保存。

## 公开复核

在研究分支根目录运行。校验脚本只依赖 Python 3.10 以上标准库。摘要与回执逐个核对 SHA-256，另检查协议、分母、配对增失、跨表恒等、排除界和失败记录。

```bash
python3 -B docs/goal/E4_67C14/verify.py
(cd docs/goal/E4_67C14 && sha256sum --check --quiet public.sha256)
```

在已配置研究环境中复核代码。服务器的全部测试使用已安装的 HY、NoPeWorld 依赖和离线资产目录，独立 HOME 与空 CUDA_VISIBLE_DEVICES。完整环境的依赖列表摘要按作业登记。

```bash
export PYTHONPATH="$PWD:$PWD/src:$PYTHONPATH"
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m unittest discover -s tests -p 'test_c14*.py' -v
python -B -m unittest discover -s tests -v
sha256sum --check --quiet docs/results.sha256
```

|快照|专项|全仓|退出|归档回归日志 SHA-256|
|---|---:|---:|---:|---|
|e845173|62|1485|0|468c2322fa8bb60bd4b1b8b49744c2ac23412d3536103f3d410ea9d7c32c1dc8|
|da5c04d|65|1488|0|8272fcedc4de378f5a20306e7a56de2cae1d3d818250e1ca154507226a0ffb77|
|7fb7bf1|68|1491|0|25103d44c5d09cb621e80cb8498df445b20307b9da186b74186d269d0f1188ba|
|2f26f26|69|1492|0|bf739f1bf3c0da6a792747d861773d144be42f8331de585b19bfff4dd31dd87f|

## 授权服务器上的复算

[命令参数表](commands.tsv)来自每个封存的 launch.sh。各小节 runs.csv 给出相应的唯一 run 目录、提交、UTC、退出码、日志和输入摘要。作业名前缀 cu27 对应 C14。运行根目录为研究工作树下的 outputs/E4_67C14_relations。参数表中的 C9、C11、C13、C14 路径指各轮运行登记中的对应作业目录，作业前缀分别是 c927、cy27、ct27、cu27。DATA 代表受控 SafeMoveBench 数据根，OUT 必须是新的空目录。原始图像、逐项数组、模型文件、日志和依赖清单留在服务器。

按相应提交运行 python -B -m experiments.E4_67C14_relations.模块名，再按表传入参数。使用已有上游回执，检查上游 exit 和 done.json，不能拿未封存目录代替。具体脚本见[实验目录](../../../experiments/E4_67C14_relations/)。如重建上游，应另开运行链，独立核对生成物和新回执，不能改写旧回执或把新输出冒充旧输入。

- 科学失败包括运动增量主比较不成立、来源绑定不可识别、局部干预非特异和乘积读出弱于简单对照。均保留原结果。工程失败 cu27joint1 在读取接近度时中止，没有评分，日志摘要保留在 [L 回执](L/runs.csv)。修正列序后创建 joint2 和 cov1。
- 工程单测阶段修正过 V3 眼高、近点距离的合成样例预期。G 合成测试还发现跨步数组改变浮点归约末位，轮换输入统一为连续布局，正式运行仍要求原始池化和 logit 逐字节复现。L 的初版测试未覆盖最后一段最接近的情况，已新增该测试。
- 各报告记录独立预审和结果审查范围。A、B、G、H、J、K 包含不同程度的服务器封存表复算，C、D、E、F、I、L 以代码、公开汇总和一致性验证为主。回执校验不能证明原始标签一定正确。未重新运行独立留出、生成闭环或实际执行候选。
- 当前结果可支持对这一组读出和物理代理条件的归因，不能由开发集反复分析建立独立泛化声明。V4 尚未定版，最终安全决策权仍由协同决策器持有。

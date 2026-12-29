# 交接单 · LingBot-World 2.0 1.3B Causal-Fast

**交付标准为另一人在同一服务器凭一条命令能重放官方样例。** 本轮只做冻结模型推理和环境交接。LECS 侧后续负责读缓存、接入和对照实验。

### 开始前

- 使用自己目录下的独立环境、源码、权重和输出。不改 HY、NoPeWorld、其他人的任务或系统依赖。用卡前和负责人协调。先检查已有文件，完全一致的组件可复用。无需下载 14B 主干。
- 固定[代码版本](https://github.com/Robbyant/lingbot-world-v2/tree/1895d300d8ac936401689b26389f51cbd36530eb)和[权重清单](../../configs/backbones/lingbot-v2-1.3b.json)。1.3B 的六片模型与索引放在 `lingbot-1.3b/transformers/`。共享组件放在 `lingbot-1.3b/assets/`，保留 `google/umt5-xxl/` 子目录。不要在模型根目录再存一份共享组件，否则上游会先读那份。总量约 18.73 GB。校验器要求实际文件，避免指向失效的缓存链接。
- 从 LECS 研究分支根目录运行下列离线检查。两个环境变量分别指向上游源码根目录及上述 `lingbot-1.3b` 目录。依赖 Python、NumPy 和 Pillow。保留输出。该步骤不会启动 GPU。

```bash
python -B -m scripts.check_lingbot_v2 "$LINGBOT_SOURCE" --weights "$LINGBOT_ROOT"
```

### 两次原生运行

1. 参照 [run_fast.sh](https://github.com/Robbyant/lingbot-world-v2/blob/1895d300d8ac936401689b26389f51cbd36530eb/run_fast.sh) 用 `examples/03` 的原图、姿态、内参和脚本中的完整提示。固定 `--task i2v-1.3B --infer_mode causal_fast --base_seed 42 --frame_num 361 --size '480*832' --chunk_size 4 --local_attn_size 18 --sink_size 6`。使用上述根目录作 `--ckpt_dir`，其 `assets/` 作 `--assets_dir`。保留原生精度与采样。不要用 NoPeWorld 的封装替代官方入口。
2. **启动脚本根据目录名选模型。** 目录名必须含 `1.3b` 或 `1p3b`，否则会进入 14B 分支。脚本还写死了 GPU 编号和并行度，先核对获准设备再运行。单卡移植须单列并行、卸载及启动差异。未获两卡时不要直接运行原脚本。
3. 相同配置、新进程、独立输出目录复跑。记录实际帧数、分辨率、耗时、每卡显存峰值、退出码和完整日志。按源码推得 269 帧、464×832（高×宽），来自 269 个姿态和输入比例。以实测为准。核对解码后帧，不只比较 MP4 容器。保留不同结果和失败记录。遇缺键、多余键、显存或版本问题，原样记下再定位。

### 交接回复模板

```text
源码目录与提交
环境路径与依赖清单
权重路径与校验文件
在新终端执行的复跑命令（含工作目录）
两次运行的输出视频、日志、退出码
实际精度、帧数、分辨率、用时、每卡显存峰值
两次重放一致性及核对方式
与官方脚本的差异、失败记录和待解决问题
```

仅私下交接服务器路径。不提交令牌、私钥、模型权重、缓存或大视频。上游依据和后续分工见[接入说明](LINGBOT_V2.md)。

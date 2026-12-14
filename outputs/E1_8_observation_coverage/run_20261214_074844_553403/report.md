# E1.8 启动失败记录

此说明由执行者按终端记录补充。首次运行从干净提交 `13c0c37894f1ee248251642476ab008260c62f19` 启动，分支 `feature/e1.8-observation-coverage`。命令如下。

```bash
/root/miniconda3/envs/wm_safety/bin/python experiments/E1_8_observation_coverage/run.py
```

记录器创建了本目录和 [config.json](config.json)，随后在 `start_run` 调用 `nvidia-smi` 时中止，返回码 1。终端错误摘录如下。

```text
File "/root/autodl-tmp/yuetao/world_model_safety/src/wms/record.py", line 52, in start_run
    gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
PermissionError: [Errno 13] Permission denied: 'nvidia-smi'
```

执行环境的 /usr/bin/nvidia-smi 为 0 字节，权限 -rw-r--r--。实验未进入采集或计时，没有环境报告、结束时间或碰撞指标。保留原配置。修复仅涉及 CPU 运行的环境记录，遇到不可用的 GPU 查询时将清单标为未知并记录异常，不改变实验输入、运动、几何或评分。

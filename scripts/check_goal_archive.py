"""Index completed attempts and verify text exports against the GPU workspace.

Public mode checks only files included in Git. --server checks the original
metadata, logs and exported artifacts by digest. It never opens private model
arrays or prints logs, credentials, device identifiers, or absolute paths.
"""
import argparse
from collections import Counter
from datetime import datetime
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parents[1]
DOC = ROOT / "docs/goal"
META = ("log", "packages", "command", "launch.sh", "devices", "status")
MIGRATION = ("run_20261220_134254_948953", "849dcb54ed1cad16ceee7baada44ce703b7b1ee3f44ecb5acb2831b6451b9462")


def migrated(record):
    return record.get("exit") == 1 and (record.get("run"), record.get("log_sha256")) == MIGRATION


PATTERN = re.compile(r"run_[0-9]{8}_[0-9]{6}_[0-9]{6}")


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def fingerprint(path):
    h = sha256()
    require(not path.is_symlink() and path.is_file(), "missing/linked " + path.name)
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def validate_name(name):
    require(re.fullmatch(r"[a-zA-Z0-9_.-]+", name) and name not in (".", ".."),
            "invalid export name")


def elapsed(start, end):
    def parse(s):
        return datetime.strptime(s, "%Y-%m-%dT%H:%M:%SZ")
    n = (parse(end) - parse(start)).total_seconds()
    require(n >= 0, "negative time")
    return int(n)


def audit_private(folder, record, exports):
    require(folder.is_dir() and not folder.is_symlink(), "private run missing " + folder.name)
    for k in ("start", "end", "commit", "exit", "timeout"):
        if k in record:
            require((folder / k).read_text().strip() == str(record[k]), "private " + k + " " + folder.name)
    for k in META:
        if k + "_sha256" in record:
            require(fingerprint(folder / k) == record[k + "_sha256"],
                    "private metadata " + folder.name + "/" + k)
    for k, pin in record.get("scheduler", {}).items():
        require(k in ("admission.jsonl", "capacity.json", "nvml.jsonl", "torch.jsonl",
                      "step.json", "verified.json") and fingerprint(folder/k) == pin,
                "scheduler metadata " + folder.name)
    for k, pin in exports.items():
        require(fingerprint(folder / "data" / k) == pin, "private export " + folder.name + "/" + k)
    if record["exit"] == 75 or migrated(record):
        require(not any((folder / "data").iterdir()), "nonempty expired queue " + folder.name)
        raw = (folder / "log").read_bytes()
        require(all(b'"event": "' + k + b'"' not in raw for k in (b"launch", b"capped", b"child_exit")),
                "admission queue launched " + folder.name)


def classify(r, legacy, successful, wall):
    # GPU seconds are process wall time inclusive of loading and verification.
    # E4.27 has a pair of extra 5 s launch intervals outside the child timestamps.
    if legacy:
        require(r["event"] == "child_exit", "missing legacy child")
        return ("gpu" if successful else "extra"), float(wall), None, r["peak"]
    if "child_exit" in r:
        child = r["child_exit"]
        require("launch" in r and (not successful or child["code"] == 0), "child status")
        return ("gpu" if successful else "extra"), child["seconds"], r["launch"]["wait"], child["peak"]
    require("launch" not in r and "capped" not in r, "launched without exit")
    if r["exit"] in (75, 143) or migrated(r):
        return "queue", 0., None, None
    return "cpu" if successful else "failed", 0., None, None


def collect(server):
    seen, entries = set(), []
    for path in sorted(DOC.glob("E4_*/**/record.json")):
        r = json.loads(path.read_bytes())
        rel = path.relative_to(DOC)
        stage_id = rel.parts[0]
        legacy = stage_id == "E4_27"
        name = path.parent.name if legacy else r["run"]
        stage = "E4_27_binding" if legacy else r["stage"]
        require(re.fullmatch(r"E4_[0-9]{2}_[a-z0-9_]+", stage) and stage.startswith(stage_id + "_")
                and PATTERN.fullmatch(name) and name not in seen, "invalid stage/run " + str(rel))
        seen.add(name)
        sha = r["commit"]
        require(re.fullmatch("[0-9a-f]{40}", sha) and r["branch"] == "research/e4-v2",
                "invalid revision")
        require(subprocess.run(["git", "cat-file", "-e", sha + "^{commit}"], cwd=ROOT).returncode == 0,
                "missing execution commit " + sha)
        wall = elapsed(r["start"], r["end"])
        successful = r["exit"] == 0 and rel.parts[1] != "stopped"
        kind, gpu, wait, peak = classify(r, legacy, successful, wall)
        require(math.isfinite(gpu) and 0 <= gpu <= wall + 2 and
                (wait is None or math.isfinite(wait) and 0 <= wait <= wall + 2), "elapsed budget")
        extra = r.get("scheduler", {})
        if extra:
            require(all(re.fullmatch("[0-9a-f]{64}", v) for v in extra.values()) and
                    set(extra).issubset({"admission.jsonl", "capacity.json", "nvml.jsonl",
                                         "torch.jsonl", "step.json", "verified.json"}),
                    "invalid scheduler record")
            if successful and "child_exit" in r:
                require({"admission.jsonl", "capacity.json", "nvml.jsonl", "torch.jsonl",
                         "step.json", "verified.json"} == set(extra), "scheduler evidence incomplete")
        metadata = META[:3] if legacy else META
        require(all(re.fullmatch("[0-9a-f]{64}", r[k + "_sha256"]) for k in metadata),
                "incomplete metadata " + str(rel))
        if legacy:
            exports = {p.name: fingerprint(p) for p in path.parent.iterdir() if p.name != path.name}
            require("events.jsonl" in exports, "missing old event table")
            if r["task"] == "capture":
                require(r["ledger_sha256"] == exports["events.jsonl"], "legacy capture drift")
            if "resume.json" in exports:
                original = json.loads((path.parent/"resume.json").read_bytes())
                require(original["source_sha256"] == fingerprint(DOC/"E4_27/original.jsonl"),
                        "reused prefix drift")
        else:
            exports = r["files"]
            for k, pin in exports.items():
                validate_name(k)
                require(fingerprint(path.parent / k) == pin, "export drift " + str(rel.parent / k))
        if server:
            audit_private(ROOT / "outputs" / stage / name, r, exports)
        entries.append(dict(number=int(stage_id[3:]), run=name, stage=stage, commit=sha, kind=kind,
                            code=r["exit"], start=r["start"], end=r["end"], seconds=wall,
                            gpu_seconds=gpu, wait_seconds=wait, peak_bytes=peak,
                            path=str(path.relative_to(ROOT)), files=len(exports), metadata=len(metadata)+len(extra)))
    require(entries, "no records")
    return sorted(entries, key=lambda r: (r["start"], r["run"]))


def summary(rows):
    counts = Counter(r["kind"] for r in rows)
    return dict(attempts=len(rows), exports=sum(r["files"] for r in rows),
                metadata=sum(r["metadata"] for r in rows), by_kind=dict(counts),
                child_seconds=sum(r["gpu_seconds"] for r in rows if r["kind"] == "gpu"),
                additional_child_seconds=sum(r["gpu_seconds"] for r in rows if r["kind"] == "extra"),
                admitted_wait_seconds=sum(r["wait_seconds"] for r in rows if r["wait_seconds"] is not None),
                unadmitted_wall_seconds=sum(r["seconds"] for r in rows if r["kind"] == "queue"),
                cpu_job_wall_seconds=sum(r["seconds"] for r in rows if r["kind"] == "cpu"))


def table(rows):
    print("# 已结束作业和私有证据索引\n")
    print("按开始时间排序。原件位于服务器 E4 v2 工作树的 outputs/实验目录/运行号/。"
          "每个链接提供相对路径、代码版本和日志散列。表内时间以秒计，峰值以 GiB 计。\n")
    print("| UTC 开始 | 实验目录 | 运行号与账本 | 提交 | 退出 | 类型 | 墙钟 | 等待或交接 | GPU 子进程 | 采样峰值 |")
    print("|---|---|---|---|---:|---|---:|---:|---:|---:|")
    titles = dict(gpu="计算", extra="中断批次", queue="未准入", cpu="CPU", failed="失败")
    for r in rows:
        path = Path(r["path"]).relative_to("docs/goal")
        wait = "—" if r["wait_seconds"] is None else f'{r["wait_seconds"]:.2f}'
        peak = "—" if r["peak_bytes"] is None else f'{r["peak_bytes"]/2**30:.3f}'
        print(f'| {r["start"][5:16].replace("T", " ")} | {r["stage"]} | [{r["run"]}]({path}) | '
              f'{r["commit"][:7]} | {r["code"]} | {titles[r["kind"]]} | {r["seconds"]} | '
              f'{wait} | {r["gpu_seconds"]:.2f} | {peak} |')
    s = summary(rows)
    print(f'\n{len(rows)} 条运行记录，{s["exports"]} 份导出文件，{s["metadata"]} 项私有元数据散列。')
    print(f'纳入工作批次的 GPU 子进程合计 {s["child_seconds"]:.2f} s，'
          f'中断批次另计 {s["additional_child_seconds"]:.2f} s。'
          f'有记录的已启动任务等待或交接合计 {s["admitted_wait_seconds"]:.2f} s，'
          f'未准入任务总墙钟 {s["unadmitted_wall_seconds"]} s。'
          f'CPU 作业墙钟合计 {s["cpu_job_wall_seconds"]} s。\n')
    print("GPU 子进程时间包括模型装载、计算和进程内审计。它不等于设备满载时间。"
          "E4.27 采用秒级 UTC 边界，未列入等待列的四段启动前准备各约 5 s。"
          "中断批次包括首次 E4.27 批次中已正常退出的官方头复核。"
          "未准入的墙钟包含启动、排队和退出。并发作业的时间不能直接作为项目历时。"
          "旧会话复用的 E4.27 原始超时和当时的准入尝试见 [接管基线](intake.md)。"
          "本表不含尚未退出的作业。退出 0 只表示技术完成。\n")
    print("从完整 Git 克隆复算 `python -B scripts/check_goal_archive.py --table`。"
          "在服务器主工作树加 `--server` 复核原始日志、元数据与导出文件的字节。"
          "E4.27 旧格式的导出散列以当前提交的公开字节为准。大数组使用逐轮复核入口。")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", action="store_true")
    parser.add_argument("--table", action="store_true")
    args = parser.parse_args()
    rows = collect(args.server)
    if args.table:
        table(rows)
    else:
        print(json.dumps(summary(rows), indent=2))


if __name__ == "__main__":
    main()

"""Admit exactly one reviewed D01 worker and up to two overlapping head checks."""
from concurrent.futures import ThreadPoolExecutor
import ctypes as c
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import threading
import time

from experiments.E4_27_binding.capacity import checked
from scripts.goal_gpu import child_env, devices_from_env, select, verify
from scripts.gpu_allocation import Continuity, supervise
from scripts.gpu_plan import GIB, Plan, STREAM
from .protocol import PACKAGE_SHA, ROOMS, check, check_assets, sha, store, verify_pack

MODULE = "experiments.E4_52_history_binding"
LIMIT = 1600
AUDIT_LIMIT = 90


def preflight():
    verify()
    check_assets(Path(os.environ["A"]))
    core = Path(os.environ["A"])/"NoPeWorld-main/nopeworld"
    for name, pin in {
        "utils/runtime.py": "bccfb5aa750b0839c2c5e99a87c5b4b61b9b18cae38dec07510fa42bc67929ce",
        "utils/rays.py": "a4c17ad9ad2757cfe72eb9b8b29acc9881e1d98b60970c353ee6032339a3b7ef",
        "paths.py": "04ed20ff63db20423004bbf2593a16c86dbdbfa889b47a73307e98fce7a24436",
        "head/candidates.py": "cd032d0dedbb59506eb515398c6e1f45ea1fd855d61f723d3b47eefa766428a3",
    }.items():
        check(sha(core/name) == pin, "NoPeWorld dependency drift "+name)
    pack = Path(os.environ["PACK"])
    check((pack.parent/"exit").read_text().strip() == "0", "unsealed CPU stage")
    verify_pack(pack, os.environ["RECEIPT"])
    for name in ("prepare.py", "protocol.py"):
        check(sha(pack.parent/"experiments/E4_52_history_binding"/name) ==
              sha(Path(__file__).with_name(name)), "packing source changed")
    baseline = pack.parent.parent
    check((baseline/"check.exit").read_text().strip() == "0" and
          (baseline/"check.log").read_text().count(": OK\n") == 62 and
          sha(baseline/"assets.sha256") == sha(Path("E4 v1/outputs/E4_15_revisit/"
                                                    "run_20261217_114216_342296/assets.sha256")),
          "current HY manifest")
    check(sha(baseline/"packages") == PACKAGE_SHA, "dependency snapshot")


def audit(root, stop, deadline):
    """Only wait for observed completions. Never acquire GPU 1 while awaiting primary files."""
    for key in ROOMS:
        exit_file = root/f"order-{key}.exit"
        while not (root/"data"/f"{key}.ready").exists():
            if stop.wait(.25) or time.monotonic() >= deadline:
                store(exit_file, dict(code=None, status="no_input_or_deadline", end=time.time()))
                return
        if time.monotonic()+AUDIT_LIMIT > deadline:
            store(exit_file, dict(code=None, status="insufficient_time", end=time.time()))
            continue
        cmd = [sys.executable, "-B", "-m", "scripts.gpu_lease", "--cards", "1",
               "--task", root.name+"-"+key, "--rank", "1", "--estimate", "12",
               "--need-mib", "8300", "--wait", "25", "--",
               sys.executable, "-B", "-m", MODULE+".order", str(root), key]
        start = time.time()
        with (root/f"order-{key}.log").open("x") as log:
            print(shlex.join(cmd), file=log, flush=True)
            proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
            try:
                code = proc.wait(timeout=AUDIT_LIMIT)
            except subprocess.TimeoutExpired:
                from scripts.gpu_allocation import finish_own
                finish_own(proc)
                code = 124
        status = {0:"completed",75:"capacity_timeout"}.get(code, "audit_failed")
        store(exit_file, dict(start=start, end=time.time(), code=code, status=status))
        if code not in (0,75):
            return


def main():
    folder = Path(os.environ["E4_OUT"]).parent
    preflight()
    check(sha(folder/"packages") == PACKAGE_SHA, "live environment change")
    plan = Plan("E4_52", 0, 12, 420, STREAM, 6*GIB,
                "HY E4.27 streamed+6 GiB BF16 commit and candidate-camera workspace")
    cmd = [sys.executable, "-B", "-m", "scripts.goal_gpu", "child", MODULE+".run"]
    (folder/"command").write_text(shlex.join(cmd)+"\n")
    env = child_env(os.environ, folder, plan)
    lib = c.CDLL("libnvidia-ml.so.1")
    checked(lib.nvmlInit_v2())
    stop = threading.Event()
    try:
        devices = devices_from_env(lib)
        primary = [item for item in devices if item[0] == 0]
        dev, slot, lock = select(primary, time.monotonic()+900, plan, folder, preflight)
        with ThreadPoolExecutor(max_workers=1) as pool:
            with lock:
                env["CUDA_VISIBLE_DEVICES"] = slot.uuid
                start = time.monotonic()
                future = pool.submit(audit, folder, stop, start+1800)
                store(folder/"launch.json", dict(start=time.time(), card=dev.index, uuid=slot.uuid,
                                                 free=slot.free, limit=LIMIT, per_audit=AUDIT_LIMIT))
                try:
                    peak, seconds = supervise(dev, Continuity(slot, plan), cmd, env, LIMIT,
                                              folder/"data", sys.stdout)
                finally:
                    stop.set()
            future.result()
        seal = json.loads((folder/"data/seal.json").read_bytes())
        check(0 < seal["allocated"] <= seal["reserved"] <= plan.allocator and peak > 0, "memory")
        for f, pin in seal["files"].items():
            check(sha(folder/"data"/f) == pin, "output changed")
        store(folder/"primary.json", dict(peak=peak, seconds=seconds, checksum=sha(folder/"data/seal.json")))
        for key in ROOMS:
            exit_file = folder/f"order-{key}.exit"
            if not exit_file.exists():
                store(exit_file, dict(code=None, status="not_started", end=time.time()))
        statuses = {k: json.loads((folder/f"order-{k}.exit").read_bytes()) for k in ROOMS}
        store(folder/"audit_status.json", statuses)
        check(all(r["code"] in (0,75,None) for r in statuses.values()), "supplement failed")
    finally:
        checked(lib.nvmlShutdown())


if __name__ == "__main__":
    main()

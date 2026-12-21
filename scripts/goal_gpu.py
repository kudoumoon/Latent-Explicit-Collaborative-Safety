"""Finite, work-conserving LECS scheduling. No CUDA contexts while queued."""
from collections import deque
import ctypes as c
import fcntl
import hashlib
import json
import os
from pathlib import Path
import runpy
import signal
import subprocess
import sys
import threading
import time

from experiments.E4_27_binding.capacity import checked, report
from scripts.gpu_allocation import Continuity, LiveDevice, supervise
from scripts.gpu_plan import efficiency, profile
from scripts.gpu_lease import available, released
from scripts.gpu_priority import companion_slots, ready, has_turn

PIN = '9ba83cbb113f4c6a0a05c5a53555309f70524e2948508765e9bfa0ae326a44e7'
PINS = Path('E4 v1/outputs/E4_15_revisit/run_20261217_114216_342296/assets.sha256')


def verify():
    job = Path(os.environ['W'])/'workspace/incoming/e427_full_20261218_073506'
    marker = (job/'pins.start').stat().st_mtime_ns
    pins = PINS.read_bytes()
    if (hashlib.sha256(pins).hexdigest() != PIN or (job/'assets.sha256').read_bytes() != pins
            or (job/'pins.exit').read_text().strip() != '0'
            or sum(s.endswith(': OK') for s in (job/'pins.log').read_text().splitlines()) != 62):
        raise ValueError('asset ledger')
    for line in pins.decode().splitlines():
        path = Path(os.environ['A'])/line.split('  ', 1)[1]
        st = path.stat()
        if max(st.st_mtime_ns, st.st_ctime_ns) >= marker:
            raise ValueError('asset drift')
    if (subprocess.check_output(['git', 'status', '--porcelain']) or
            subprocess.check_output(['git', 'rev-parse', 'HEAD']).decode().strip()
            != os.environ['REV']):
        raise ValueError('revision drift')
    report('assets_verified', ledger=PIN)


def eligible(state, plan, variation=0):
    return state.free >= plan.need+variation and not state.owned


def devices_from_env(lib):
    devices = []
    for spec in os.environ["LECS_DEVICES"].split(","):
        index, uuid = spec.split("=", 1)
        if index not in ("0", "1") or not uuid.startswith("GPU-"):
            raise ValueError("unknown device")
        devices.append((int(index), LiveDevice(lib, int(index), uuid)))
    if sorted(i for i, _ in devices) != [0, 1] or len({d.uuid for _, d in devices}) != 2:
        raise ValueError("expected both approved devices with distinct UUIDs")
    return devices


def downward(samples):
    # Account for recent drops, never penalize the release of memory.
    return max([0]+[a-b for a, b in zip(samples, list(samples)[1:])])


def select(devices, deadline, plan, folder, before_launch=None):
    control = Path(os.environ["W"])/"workspace/research_control"
    tag = os.environ.get("LECS_PRIORITY", "")
    samples = {i: deque(maxlen=9) for i, _ in devices}
    report("ready", **plan.record())
    with ready(control, folder.name, tag, plan.rank, plan.need, plan.seconds, samples) as ticket:
        with (folder/"admission.jsonl").open("x", buffering=1) as audit:
            while time.monotonic() < deadline:
                now = time.monotonic()
                choices = []
                for i, dev in devices:
                    state = available(control, i, dev.sample())
                    samples[i].append(state.free)
                    swing = downward(samples[i])
                    eta = efficiency(state, plan, swing)
                    choices.append((eta, i, dev, state, swing))
                free = {i: state.free-swing for _, i, _, state, swing in choices}
                other = companion_slots(control, ticket, free)
                # If another READY task can fit on just one card, try the other
                # card first. Otherwise use the lowest predicted time.
                ranked = sorted(choices, key=lambda row: (other == {row[1]}, row[0], row[1]))
                for eta, i, dev, state, swing in ranked:
                    status = "memory"
                    final_reading = {}
                    if eligible(state, plan, swing) and not has_turn(
                            control, ticket, i, state.free-swing):
                        status = "priority"
                    elif eligible(state, plan, swing):
                        lock = (control/f"gpu{i}.lock").open("a")
                        admitted = False
                        try:
                            try:
                                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                            except BlockingIOError:
                                status = "project_lock"
                            else:
                                if not released(control, i, deadline):
                                    raise SystemExit(75)
                                fresh = dev.sample()
                                extra = max(swing, state.free-fresh.free)
                                final_reading.update(recheck_free=fresh.free, fresh_free=fresh.free,
                                                     applied_variation=extra)
                                if not eligible(fresh, plan, extra):
                                    status = "memory_recheck"
                                elif not has_turn(control, ticket, i, fresh.free-extra):
                                    status = "priority"
                                else:
                                    if before_launch:
                                        before_launch()
                                        final = dev.sample()
                                        extra = max(extra, fresh.free-final.free,
                                                    state.free-final.free)
                                        fresh = final
                                        final_reading.update(fresh_free=fresh.free,
                                                             applied_variation=extra)
                                    if not eligible(fresh, plan, extra):
                                        status = "last_drop"
                                        samples[i].append(fresh.free)
                                    elif time.monotonic() >= deadline:
                                        status = "expired"
                                    else:
                                        report("selected", card=i, free=fresh.free, sm=fresh.sm,
                                               initial_free=state.free, **final_reading,
                                               peers=len(fresh.peers), variation=extra, estimate=eta)
                                        admitted = True
                                        return dev, fresh, lock
                        finally:
                            if not admitted:
                                lock.close()
                    print(json.dumps(dict(utc=time.time(), card=i, free=state.free,
                                         sm=state.sm, engine=state.engine, peers=len(state.peers),
                                         variation=swing, projected=eta, reason=status,
                                         **final_reading)), file=audit)
                time.sleep(max(0., min(deadline, now+1)-time.monotonic()))
    raise SystemExit(75)


def telemetry(cuda, path, stopping, stream):
    """Read allocator counters on the one visible device. No stream or graph changes."""
    def sample():
        print(json.dumps(dict(utc=time.time(), allocated=cuda.memory_allocated(0),
                              reserved=cuda.memory_reserved(0),
                              peak_allocated=cuda.max_memory_allocated(0),
                              peak_reserved=cuda.max_memory_reserved(0))), file=stream, flush=True)
    try:
        sample()
        while not stopping.wait(1.):
            sample()
        sample()
    except Exception:
        # Propagate through the future in worker. Never turn a sensor failure into data.
        report("sensor_error", sensor=path.name)
        raise


def worker(module, args):
    if (c.CDLL(None).prctl(1, signal.SIGKILL, 0, 0, 0)
            or os.getppid() != int(os.environ['LECS_PARENT'])):
        raise RuntimeError('missing supervisor')
    import torch
    from concurrent.futures import ThreadPoolExecutor
    if torch.cuda.device_count() != 1 or torch.cuda.memory_reserved() != 0:
        raise RuntimeError('device state before allocation')
    total = torch.cuda.get_device_properties(0).total_memory
    cap = int(os.environ["LECS_LIMIT_BYTES"])
    root = Path(os.environ["E4_OUT"]).parent
    plan = json.loads((root/"capacity.json").read_text())
    if not 0 < cap == plan["allocator"] < plan["need"] <= total:
        raise ValueError("unverified allocator plan")
    torch.cuda.set_per_process_memory_fraction(cap/total, 0)
    from scripts.write_jobs import CALIBRATE
    if module != CALIBRATE:
        report('capped', cap=cap, total=total, torch=torch.__version__)
    sys.argv = [module, *args]
    stopping = threading.Event()
    path = root/"torch.jsonl"
    continuation = module == CALIBRATE
    if continuation:
        if not path.is_file() or not (root/"data/natural.json").is_file():
            raise ValueError("missing first process")
        report("calibration_worker", cap=cap, torch=torch.__version__)
    with path.open("a" if continuation else "x") as out, ThreadPoolExecutor(max_workers=1) as pool:
        sensor = pool.submit(telemetry, torch.cuda, path, stopping, out)
        try:
            runpy.run_module(module, run_name="__main__")
        except torch.cuda.OutOfMemoryError:
            report("allocation_failure", **{k: v for k, v in torch.cuda.memory_stats().items()
                                             if k in ("num_ooms", "num_alloc_retries")})
            raise
        finally:
            stopping.set()
            sensor.result()


def child_env(env, folder, plan):
    with (folder/"capacity.json").open("x") as stream:
        print(json.dumps(plan.record()), file=stream)
    return dict(env, LECS_PARENT=str(os.getpid()),
                LECS_LIMIT_BYTES=str(plan.allocator), E4_OUT=str(folder/"data"))


def main():
    if sys.argv[1] == "child":
        return worker(sys.argv[2], sys.argv[3:])
    folder = Path(os.environ["E4_OUT"]).parent
    timeout = int((folder/"timeout").read_text())
    max_wait = int(os.environ["LECS_WAIT"])
    if not (0 < timeout <= 2400 and 0 < max_wait <= 7200):
        raise ValueError("bounds")
    family = {"experiments.E4_30_decode.run": "roundtrip",
              "experiments.E4_34_prefix.run": "prefix"}.get(sys.argv[1])
    if not family or len(sys.argv) != 2:
        raise ValueError("use series for E4.38/44 or preflight a new native profile")
    plan = profile(family)
    verify()
    lib = c.CDLL("libnvidia-ml.so.1")
    checked(lib.nvmlInit_v2())
    try:
        devices = devices_from_env(lib)
        cmd = [sys.executable, "-B", "-m", "scripts.goal_gpu", "child", *sys.argv[1:]]
        env = child_env(os.environ, folder, plan)
        start = time.monotonic()
        device, slot, lock = select(devices, start+max_wait, plan, folder, verify)
        with lock:
            env["CUDA_VISIBLE_DEVICES"] = slot.uuid

            def on_start():
                report("launch", uuid=slot.uuid, card=device.index, shared=bool(slot.peers),
                       timeout=timeout, wait=time.monotonic()-start, args=sys.argv[1:],
                       allocator_bytes=plan.allocator)

            supervise(device, Continuity(slot, plan), cmd, env, timeout, folder/"data",
                      sys.stdout, on_start)
    finally:
        checked(lib.nvmlShutdown())


if __name__ == "__main__":
    main()

"""One finite research task. No CUDA context before admission, no system-wide locks."""
import ctypes as c
import fcntl
import hashlib
import os
from pathlib import Path
import runpy
import signal
import subprocess
import sys
import time

from experiments.E4_27_binding.capacity import Device, GIB, checked, report
from scripts.gpu_priority import permitted

PIN = '9ba83cbb113f4c6a0a05c5a53555309f70524e2948508765e9bfa0ae326a44e7'
PINS = Path('E4 v1/outputs/E4_15_revisit/run_20261217_114216_342296/assets.sha256')


def eligible(s):
    return (s.sm == s.engine == 0 and s.free >= (30 if s.peers else 42)*GIB
            and all(start > 0 and flag in ('T', 'S') and 0 < used < 2**64-1
                    for _, start, flag, used in s.peers))


def protect(slot, now):
    if (slot.uuid != now.uuid or slot.peers != now.peers or now.free < 7*GIB
            or now.owned > (22 if slot.peers else 37)*GIB):
        raise RuntimeError('GPU membership, activity, reserve or process budget changed')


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


def select(devices, deadline):
    first = {}
    prev = {}
    log_at = 0
    while time.monotonic() < deadline:
        now = time.monotonic()
        for i, dev in devices:
            s = dev.sample()
            if now >= log_at:
                report('admission', card=i, free=s.free, peers=len(s.peers), sm=s.sm, engine=s.engine)
            if not eligible(s):
                first.pop(i, None)
                continue
            if prev.get(i) != s.peers:
                first[i] = now
                prev[i] = s.peers
            if now-first.setdefault(i, now) < (60 if s.peers else 10):
                continue
            lock = (Path(os.environ['W'])/f'workspace/research_control/gpu{i}.lock').open('a')
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                lock.close()
                continue
            if not permitted(Path(os.environ['W'])/'workspace/research_control', i,
                             os.environ.get('LECS_PRIORITY', '')):
                lock.close()
                first.pop(i, None)
                continue
            state = dev.sample()
            if eligible(state) and state.peers == s.peers and state.uuid == s.uuid:
                return dev, state, lock
            lock.close()
            first.pop(i, None)
        if now >= log_at:
            log_at = now+60
        time.sleep(1 if first else 5)
    raise SystemExit(75)


def supervised(device, slot, args, seconds, wait):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=slot.uuid, LECS_PARENT=str(os.getpid()),
               LECS_LIMIT_GIB='20' if slot.peers else '35')
    cmd = [sys.executable, '-B', '-m', 'scripts.goal_gpu', 'child', *args]
    verify()
    initial = device.sample()
    protect(slot, initial)
    if not eligible(initial):
        raise RuntimeError('lost slot')
    report('launch', uuid=slot.uuid, shared=bool(slot.peers), timeout=seconds,
           wait=wait, args=args, allocator_gib=int(env['LECS_LIMIT_GIB']))
    start = time.monotonic()
    peak, reserve, log_at = 0, slot.free, 0
    proc = subprocess.Popen(cmd, env=env)
    try:
        while proc.poll() is None:
            s = device.sample(proc.pid)
            peak, reserve = max(peak, s.owned), min(reserve, s.free)
            elapsed = time.monotonic()-start
            protect(slot, s)
            if elapsed >= seconds:
                raise TimeoutError('GPU deadline')
            if elapsed >= log_at:
                report('watch', elapsed=elapsed, peak=peak, reserve=reserve, sm=s.sm)
                log_at = elapsed+30
            time.sleep(.1)
    finally:
        if proc.poll() is None:
            proc.kill()
        rc = proc.wait()
        report('child_exit', code=rc, seconds=time.monotonic()-start, peak=peak, reserve=reserve)
    if rc:
        raise RuntimeError(f'GPU child exited {rc}')


def worker(module, args):
    if (c.CDLL(None).prctl(1, signal.SIGKILL, 0, 0, 0)
            or os.getppid() != int(os.environ['LECS_PARENT'])):
        raise RuntimeError('missing supervisor')
    import torch
    if torch.cuda.device_count() != 1 or torch.cuda.memory_reserved() != 0:
        raise RuntimeError('device state before allocation')
    total = torch.cuda.get_device_properties(0).total_memory
    cap = int(os.environ['LECS_LIMIT_GIB'])*GIB
    torch.cuda.set_per_process_memory_fraction(cap/total, 0)
    report('capped', cap=cap, total=total, torch=torch.__version__)
    sys.argv = [module, *args]
    runpy.run_module(module, run_name='__main__')


def main():
    if sys.argv[1] == 'child':
        return worker(sys.argv[2], sys.argv[3:])
    timeout = int((Path(os.environ['E4_OUT']).parent/'timeout').read_text())
    max_wait = int(os.environ['LECS_WAIT'])
    if not (0 < timeout <= 2400 and 0 < max_wait <= 7200):
        raise ValueError('bounds')
    verify()
    lib = c.CDLL('libnvidia-ml.so.1')
    checked(lib.nvmlInit_v2())
    try:
        devices = []
        for spec in os.environ['LECS_DEVICES'].split(','):
            index, uuid = spec.split('=', 1)
            if index not in ('0', '1'):
                raise ValueError('unknown card')
            device = Device(lib, int(index))
            if device.uuid != uuid:
                raise ValueError('GPU UUID mismatch')
            devices.append((int(index), device))
        start = time.monotonic()
        device, slot, lock = select(devices, start+max_wait)
        with lock:
            supervised(device, slot, sys.argv[1:], timeout, time.monotonic()-start)
    finally:
        checked(lib.nvmlShutdown())


if __name__ == '__main__':
    main()

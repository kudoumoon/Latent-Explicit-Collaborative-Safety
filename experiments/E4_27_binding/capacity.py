"""Admission and supervision for one CUDA subprocess. No GPU context in the parent."""
import ctypes as c
from dataclasses import dataclass
import json
import os
from pathlib import Path
import subprocess
import sys
import time

MIB = 2**20
GIB = 2**30


class Memory(c.Structure):
    _fields_ = [(name, c.c_ulonglong) for name in ('total', 'free', 'used')]


class Util(c.Structure):
    _fields_ = [('gpu', c.c_uint), ('memory', c.c_uint)]


class Proc(c.Structure):
    _fields_ = [('pid', c.c_uint), ('used', c.c_ulonglong),
                ('gpu_instance', c.c_uint), ('compute_instance', c.c_uint)]


def checked(rc):
    if rc:
        raise RuntimeError(f'NVML status {rc}')


@dataclass(frozen=True)
class State:
    uuid: str
    free: int
    sm: int
    engine: int
    peers: tuple
    owned: int = 0


def signature(pid):
    # A sleeping network service or a briefly idle training process is live.
    # Do not inspect arguments, send signals, or modify any peer.
    path = Path('/proc')/str(pid)
    try:
        stat = (path/'stat').read_text().rsplit(')', 1)[1].split()
        status = stat[0]
        if status == 'T':
            threads = list((path/'task').iterdir())
            if not threads or not all((t/'stat').read_text().rsplit(')', 1)[1].split()[0] == 'T'
                                      for t in threads):
                status = '?'
        return int(stat[19]), status
    except (FileNotFoundError, ProcessLookupError):
        return -1, '?'


class Device:
    def __init__(self, lib, i):
        self.lib = lib
        self.d = c.c_void_p()
        checked(lib.nvmlDeviceGetHandleByIndex_v2(i, c.byref(self.d)))
        uid = c.create_string_buffer(96)
        checked(lib.nvmlDeviceGetUUID(self.d, uid, len(uid)))
        self.uuid = uid.value.decode('ascii')

    def sample(self, owner=None):
        lib, d = self.lib, self.d
        mem, util = Memory(), Util()
        checked(lib.nvmlDeviceGetMemoryInfo(d, c.byref(mem)))
        checked(lib.nvmlDeviceGetUtilizationRates(d, c.byref(util)))
        n = c.c_uint(128)
        processes = (Proc*128)()
        checked(lib.nvmlDeviceGetComputeRunningProcesses_v3(d, c.byref(n), processes))
        peers, owned = [], 0
        for p in processes[:n.value]:
            if p.pid == owner:
                owned += p.used
            else:
                peers.append((p.pid, *signature(p.pid), p.used))
        return State(self.uuid, mem.free, util.gpu, util.memory, tuple(sorted(peers)), owned)


def shared_uuid():
    return os.environ.get('E427_SHARED_UUID')


def same_slot(before, now):
    if not shared_uuid():
        return before.uuid == now.uuid and before.peers == now.peers
    # A pre-existing job may switch between running, sleeping and I/O wait. Never
    # admit an unknown process, a reused PID or a changed allocation.
    def identities(state):
        return [(pid, start, used) for pid, start, status, used in state.peers]
    return (before.uuid == now.uuid == shared_uuid() and
            all(start > 0 and status in ('R', 'S', 'D', 'T') and 0 < used < 2**64-1
                for pid, start, status, used in now.peers) and
            identities(before) == identities(now))


def permitted(state):
    if shared_uuid():
        return (same_slot(state, state) and state.free >= 22*GIB and
                (bool(state.peers) or state.sm == state.engine == 0))
    # Only a kernel-reported group stop qualifies for unattended sharing.
    # T must be confirmed for every peer, not just an idle utilization sample.
    return (state.sm == state.engine == 0 and
            state.free >= (28 if state.peers else 42)*GIB and
            all(status == 'T' and start > 0 and 0 < used < 2**64-1
                for pid, start, status, used in state.peers))


def guard(before, now):
    if not same_slot(before, now):
        raise RuntimeError('GPU identity, peer membership, state or allocation changed')
    limit = 15.5 if shared_uuid() else (20 if before.peers else 37)
    if now.free < 7*GIB or now.owned > limit*GIB:
        raise RuntimeError('device reserve or process budget breached')


def report(event, **kw):
    print(json.dumps(dict(utc=time.strftime('%FT%TZ', time.gmtime()), event=event, **kw)),
          flush=True)


def select(devices, deadline):
    if shared_uuid():
        index = int(os.environ.get('E427_SHARED_INDEX', '1'))
        if index not in (0, 1) or index >= len(devices) or devices[index].uuid != shared_uuid():
            raise RuntimeError('shared job requires verified GPU index and UUID')
        d = devices[index]
        s = d.sample()
        report('shared_inspect', **vars(s))
        if not permitted(s):
            raise RuntimeError('shared device unavailable')
        return d, s
    first = {}
    previous = {}
    log_at = 0
    while time.monotonic() < deadline:
        now = time.monotonic()
        ready = []
        for d in devices:
            s = d.sample()
            if now >= log_at:
                report('poll', **vars(s))
            if not permitted(s):
                first.pop(d.uuid, None)
                continue
            if previous.get(d.uuid) != s.peers:
                first[d.uuid] = now
                previous[d.uuid] = s.peers
            age = now-first.setdefault(d.uuid, now)
            if age >= (60 if s.peers else 10):
                ready.append((d, s))
        if ready:
            return min(ready, key=lambda pair: (len(pair[1].peers), devices.index(pair[0]) != 1))
        if now >= log_at:
            log_at = now+60
        time.sleep(1 if first else 10)
    raise SystemExit(75)


def supervise(d, s, task, seconds, run):
    env = dict(os.environ, E427_MONITOR_PID=str(os.getpid()), CUDA_VISIBLE_DEVICES=s.uuid, E4_OUT=str(run/'data'),
               E427_MODE='stream' if shared_uuid() or s.peers else 'resident')
    cmd = [sys.executable, '-B', '-m', 'experiments.E4_27_binding.worker', task]
    check = d.sample()
    if check.uuid != s.uuid:
        raise RuntimeError('device identity changed')
    if not same_slot(s, check) or not permitted(check):
        # No subprocess exists. This is still the same queue entry.
        report('slot_lost_before_launch', task=task, **vars(check))
        if shared_uuid():
            raise RuntimeError('shared slot changed before launch')
        return False
    guard(s, check)
    (run/'devices').write_text(json.dumps(vars(check))+'\n')
    (run/'command').write_text(json.dumps(dict(task=task, command=cmd, mode=env['E427_MODE'],
                                                timeout=seconds, device=s.uuid))+'\n')
    (run/'start').write_text(time.strftime('%FT%TZ\n', time.gmtime()))
    start = time.monotonic()
    report('launch', task=task, **vars(check))
    with (run/'log').open('xb') as f:
        child = subprocess.Popen(cmd, env=env, stdout=f, stderr=subprocess.STDOUT)
        peak, reserve, log_at = 0, s.free, 0
        try:
            while child.poll() is None:
                current = d.sample(child.pid)
                try:
                    guard(s, current)
                except RuntimeError:
                    report('guard_stop', task=task, **vars(current))
                    raise
                peak = max(peak, current.owned)
                reserve = min(reserve, current.free)
                elapsed = time.monotonic()-start
                if elapsed >= seconds:
                    raise TimeoutError(task)
                if elapsed >= log_at:
                    report('watch', task=task, peak=peak, minimum_free=reserve, **vars(current))
                    log_at = elapsed+30
                time.sleep(.05 if shared_uuid() else .2)
        finally:
            if child.poll() is None:
                child.kill()
            rc = child.wait()
            report('child_exit', task=task, code=rc, peak=peak, minimum_free=reserve)
        if rc:
            raise RuntimeError(f'{task} exited {rc}')
    return True


def check_assets(track):
    pins = Path('E4 v1/outputs/E4_15_revisit/run_20261217_114216_342296/assets.sha256')
    assets = Path(os.environ['A'])
    marker = (track/'pins.start').stat().st_mtime_ns
    lines = pins.read_text().splitlines()
    if len(lines) != 62:
        raise ValueError('asset count')
    for line in lines:
        path = assets/line.split('  ', 1)[1]
        if max(path.stat().st_mtime_ns, path.stat().st_ctime_ns) >= marker:
            raise ValueError('asset changed during queue')
    subprocess.run(['sha256sum', '--quiet', '-c', 'scored/inputs.sha256'],
                   cwd=os.environ['PANEL'], check=True)


def launch_when_ready(devices, deadline, track, task, limit, run):
    while True:
        d, s = select(devices, deadline)
        check_assets(track)
        if (subprocess.check_output(['git', 'status', '--porcelain']) or
                subprocess.check_output(['git', 'rev-parse', 'HEAD']).decode().strip()
                != os.environ['REV']):
            raise RuntimeError('checkout drift')
        if time.monotonic() >= deadline:
            raise SystemExit(75)
        if supervise(d, s, task, limit, run):
            return


def main():
    lib = c.CDLL('libnvidia-ml.so.1')
    checked(lib.nvmlInit_v2())
    try:
        n = c.c_uint()
        checked(lib.nvmlDeviceGetCount_v2(c.byref(n)))
        devices = [Device(lib, i) for i in range(n.value)]
        if not devices:
            raise RuntimeError('no CUDA device')
        if sys.argv[1:] == ['inspect']:
            for d in devices:
                s = d.sample()
                report('inspect', eligible=permitted(s), **vars(s))
            return
        if sys.argv[1:]:
            raise ValueError(sys.argv[1:])
        track = Path(os.environ['TRACK'])
        deadline = time.monotonic()+24*3600
        for task, limit in [('official', 600), ('capture', 2400)]:
            stamp = time.strftime('%Y%m%d_%H%M%S', time.gmtime())+f'_{time.time_ns()%1000000:06d}'
            run = Path(os.environ['W'])/'E4 v2/outputs/E4_27_binding'/('run_'+stamp)
            run.mkdir(parents=True)
            (run/'data').mkdir()
            with (track/'runs').open('a') as file:
                print(run, file=file)
            (run/'queued').write_text(time.strftime('%FT%TZ\n', time.gmtime()))
            (run/'commit').write_text(os.environ['REV']+'\n')
            (run/'packages').write_bytes((track/'packages').read_bytes())
            ok = False
            try:
                launch_when_ready(devices, deadline, track, task, limit, run)
                ok = True
            finally:
                (run/'end').write_text(time.strftime('%FT%TZ\n', time.gmtime()))
                (run/'exit').write_text('0\n' if ok else '1\n')
            if task == 'capture':
                with (track/'features').open('x') as f:
                    print(run/'data', file=f)
    finally:
        checked(lib.nvmlShutdown())


if __name__ == '__main__':
    main()

"""D02a. A single finite allocation, with per-process NVML checks.

The lock coordinates LECS jobs only. No process outside our Popen handle is signalled.
"""
import ctypes as c
from dataclasses import dataclass
import json
from pathlib import Path
import subprocess
import time

from experiments.E4_27_binding.capacity import Device, GIB, checked, report
from scripts.goal_gpu import eligible

NVML_NOT_FOUND = 6


class Conflict(RuntimeError):
    pass


class Load(c.Structure):
    _fields_ = [("pid", c.c_uint), ("stamp", c.c_ulonglong),
                ("sm", c.c_uint), ("memory", c.c_uint), ("enc", c.c_uint), ("dec", c.c_uint)]


def sample_time():
    return time.time_ns()//1000


class LiveDevice:
    def __init__(self, lib, index, uuid):
        self.lib = lib
        self.index = index
        self.uuid = uuid
        self.handle = Device(lib, index)
        self.verify_id()

    def verify_id(self):
        live = Device(self.lib, self.index)
        if live.uuid != self.uuid or self.handle.d.value != live.d.value:
            raise Conflict("device_uuid_or_handle")

    def sample(self, owner=None):
        self.verify_id()
        return self.handle.sample(owner)

    def activity(self, since):
        """NVML timestamp is in CPU microseconds. Never ignore a failed query."""
        size = c.c_uint(512)
        data = (Load * size.value)()
        rc = self.lib.nvmlDeviceGetProcessUtilization(
            self.handle.d, data, c.byref(size), c.c_ulonglong(since))
        if rc == NVML_NOT_FOUND:
            return set()
        checked(rc)
        if size.value > len(data):
            raise Conflict("utilization_overflow")
        busy = set()
        for row in data[:size.value]:
            if row.stamp < since or row.stamp > sample_time() or not row.pid:
                raise Conflict("invalid_utilization_clock")
            if max(row.sm, row.memory, row.enc, row.dec):
                busy.add(row.pid)
        return busy


@dataclass
class Policy:
    shared: bool

    @property
    def allocator(self):
        return 20 if self.shared else 35

    @property
    def cap(self):
        return 22 if self.shared else 37

    @property
    def floor(self):
        return 30 if self.shared else 42


def index_peers(peers):
    state = {}
    for pid, birth, flag, memory in peers:
        if (pid in state or pid <= 0 or birth <= 0 or flag not in ("R", "S", "D", "T")
                or not 0 < memory < 2**64-1):
            raise Conflict("unknown_identity_or_allocation")
        state[pid] = (birth, flag, memory)
    return state


class Continuity:
    def __init__(self, initial):
        if not eligible(initial):
            raise Conflict("not_admitted")
        self.uuid = initial.uuid
        self.policy = Policy(bool(initial.peers))
        self.live = index_peers(initial.peers)
        self.last_state = initial
        self.since = sample_time()
        self.last = time.monotonic()
        self.samples = 0
        self.transitions = self.released = self.left = 0

    def check(self, state, busy):
        if self.uuid != state.uuid:
            raise Conflict("device_changed")
        if state.free < 7*GIB:
            raise Conflict("free_below_7_GiB")
        if not 0 <= state.owned <= self.policy.cap*GIB:
            raise Conflict("own_memory_cap")
        peers = index_peers(state.peers)
        if set(peers) - set(self.live):
            raise Conflict("new_compute_process")
        for pid, (birth, flag, used) in peers.items():
            prior, old_flag, old_used = self.live[pid]
            if prior != birth:
                raise Conflict("reused_process_id")
            if old_flag == "T" and flag != "T":
                raise Conflict("parked_process_resumed")
            if used > old_used:
                raise Conflict("resident_allocation_grew")
        if busy & self.live.keys():
            raise Conflict("resident_device_activity")
        if busy:
            raise Conflict("unattributed_device_activity")
        for pid, (_, flag, used) in peers.items():
            _, old_flag, old_used = self.live[pid]
            self.transitions += flag != old_flag
            self.released += old_used-used
        self.left += len(self.live)-len(peers)
        self.live = peers
        self.samples += 1

    def poll(self, dev, owner=None):
        now = sample_time()
        if now < self.since:
            raise Conflict("clock_regressed")
        state = dev.sample(owner)
        self.last_state = state
        # Use an overlapping interval, including the previous NVML update.
        busy = dev.activity(max(0, self.since-1_500_000))
        if owner is not None:
            busy.discard(owner)
        self.since = now
        if time.monotonic() - self.last > 5:
            raise Conflict("monitor_gap")
        self.check(state, busy)
        self.last = time.monotonic()
        return state

    def ready(self, state):
        return (not state.owned and state.sm == state.engine == 0
                and state.free >= self.policy.floor*GIB
                and all(r[2] in ("T", "S") for r in state.peers))

    def stats(self):
        return dict(samples=self.samples, state_changes=self.transitions,
                    released_bytes=self.released, resident_departures=self.left,
                    resident_count=len(self.live))


def finish_own(proc):
    """Only the exact child handle. Never signal a peer or an entire process group."""
    if proc.poll() is None:
        proc.terminate()
        try:
            return proc.wait(timeout=2.)
        except subprocess.TimeoutExpired:
            if proc.poll() is None:
                proc.kill()
    return proc.wait()


def progress(root):
    result = {"last_complete_checkpoint": None, "generation_rows": 0, "video_rows": 0,
              "checked_groups": 0, "incomplete_last_record": False}
    path = Path(root)/"events.jsonl"
    if path.is_file():
        with path.open("rb") as f:
            for line in f:
                if not line.endswith(b"\n"):
                    result["incomplete_last_record"] = True
                    break
                event = json.loads(line)
                stage = event.get("stage")
                if stage == "checkpoint":
                    result["last_complete_checkpoint"] = event["seed"]
                if stage in ("video", "generation"):
                    result[stage+"_rows"] += 1
                if stage == "checked":
                    result["checked_groups"] += 1
    return result


def supervise(dev, guard, cmd, env, budget, output, log, deadline=None):
    """Keep per-child metrics for successful, failed and interrupted work."""
    state = guard.poll(dev)
    if not guard.ready(state):
        raise Conflict("lost_before_child")
    reserve, peak = state.free, 0
    log_at = start = time.monotonic()
    if deadline is not None and start >= deadline:
        raise Conflict("handoff_limit_at_launch")
    child = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
    try:
        while child.poll() is None:
            state = guard.poll(dev, child.pid)
            reserve, peak = min(reserve, state.free), max(peak, state.owned)
            now = time.monotonic()
            if now-start >= budget:
                raise Conflict("child_time_limit")
            if now >= log_at:
                report("watch", elapsed=now-start, peak=peak, reserve=reserve, sm=state.sm,
                       **guard.stats())
                log_at = now+30
            time.sleep(.1)
        finished = time.monotonic()
        state = guard.poll(dev, child.pid)
        if time.monotonic()-start > budget:
            raise Conflict("child_time_limit_at_exit")
        if child.returncode:
            raise Conflict("child_failed")
    except BaseException as error:
        finish_own(child)
        report("guard_stop", reason=str(error) if isinstance(error, Conflict) else type(error).__name__,
               last_free=guard.last_state.free, last_owned=guard.last_state.owned,
               shared=guard.policy.shared, **guard.stats(), **progress(output))
        raise
    finally:
        code = child.returncode if child.returncode is not None else finish_own(child)
        reserve = min(reserve, guard.last_state.free)
        peak = max(peak, guard.last_state.owned)
        report("child_exit", code=code, seconds=time.monotonic()-start,
               peak=peak, reserve=reserve, **guard.stats())
    return child.pid, finished

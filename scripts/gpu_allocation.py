"""V3. Finite execution on a shared card. Observe peers, supervise only our child.

The lock coordinates LECS jobs only. No process outside our Popen handle is signalled.
"""
import ctypes as c
import json
from pathlib import Path
import subprocess
import time

from experiments.E4_27_binding.capacity import Device, GIB, checked, report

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


class Continuity:
    def __init__(self, initial, plan):
        self.uuid = initial.uuid
        self.plan = plan
        self.live = initial.peers
        self.last_state = initial
        self.samples = self.transitions = self.pressure = self.gaps = 0
        self.last = time.monotonic()
        if not self.ready(initial):
            raise Conflict("not_admitted")

    def check(self, state):
        self.last_state = state
        if self.uuid != state.uuid:
            raise Conflict("device_changed")
        if not (0 <= state.owned < 2**64-1 and 0 <= state.free < 2**64-1):
            raise Conflict("invalid_memory_sample")
        self.transitions += self.live != state.peers
        self.live = state.peers
        # Allocator is bounded inside CUDA. Never infer failure from another
        # process, utilization, or even temporary loss of our headroom.
        self.pressure += state.free+state.owned < self.plan.cap
        self.samples += 1

    def poll(self, dev, owner=None):
        state = dev.sample(owner)
        self.check(state)
        now = time.monotonic()
        self.gaps += now-self.last > 5
        self.last = now
        return state

    def ready(self, state):
        return state.uuid == self.uuid and not state.owned and state.free >= self.plan.need

    def stats(self):
        return dict(samples=self.samples, peer_changes=self.transitions,
                    pressure_samples=self.pressure, monitor_gaps=self.gaps, peers=len(self.live))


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
              "checked_groups": 0, "physical_units": 0, "incomplete_last_record": False}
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
                    result["physical_units"] += int("file" in event)
                if stage == "checked":
                    result["checked_groups"] += 1
                    result["physical_units"] += 1
    return result


def supervise(dev, guard, cmd, env, budget, output, log, on_start=None, successor=None):
    """Persist every child outcome. A failed shard always requires reconciliation."""
    # The final sample came after verification under this device lock.
    state = guard.last_state
    reserve, peak = state.free, 0
    tick = start = time.monotonic()
    prior = (start, 0, 0)
    path = Path(output).parent/"nvml.jsonl"
    with path.open("x", buffering=1) as trace:
        child = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
        try:
            if on_start:
                on_start()
            while True:
                if child.poll() is not None:
                    if successor is None or child.returncode:
                        break
                    # One predefined calibration worker after isolated natural decoding.
                    # Same lock, wall deadline, telemetry, device and process memory limit.
                    guard.poll(dev, child.pid)
                    reserve, peak = min(reserve, guard.last_state.free), max(peak, guard.last_state.owned)
                    if time.monotonic()-start >= budget:
                        raise Conflict("child_time_limit_before_calibration")
                    report("natural_worker_exit", code=child.returncode,
                           seconds=time.monotonic()-start, peak=peak)
                    child = subprocess.Popen(successor, env=env, stdout=log, stderr=subprocess.STDOUT)
                    successor = None
                    continue
                state = guard.poll(dev, child.pid)
                reserve, peak = min(reserve, state.free), max(peak, state.owned)
                now = time.monotonic()
                if now-start >= budget:
                    raise Conflict("child_time_limit")
                if now >= tick:
                    counts = progress(output)
                    elapsed = now-start
                    n = counts["physical_units"]
                    dt = now-prior[0]
                    row = dict(utc=time.time(), elapsed=elapsed, peak=peak, free=state.free,
                               owned=state.owned, sm=state.sm, engine=state.engine,
                               growth_Bps=(state.owned-prior[1])/dt if dt else None,
                               units_per_s=n/elapsed if elapsed else None,
                               recent_units_per_s=(n-prior[2])/dt if dt else None,
                               **counts, **guard.stats())
                    print(json.dumps(row), file=trace)
                    if elapsed < 1 or int(elapsed)//30 > int(prior[0]-start)//30:
                        report("watch", elapsed=elapsed, peak=peak, reserve=reserve,
                               owned=state.owned, sm=state.sm, units=n, **guard.stats())
                    prior = (now, state.owned, n)
                    tick = now+1
                time.sleep(.1)
            finished = time.monotonic()
            guard.poll(dev, child.pid)
            if finished-start > budget:
                raise Conflict("child_time_limit_at_exit")
            if child.returncode:
                raise Conflict("child_failed")
        except BaseException as error:
            finish_own(child)
            report("guard_stop", reason=str(error) if isinstance(error, Conflict)
                   else type(error).__name__, last_free=guard.last_state.free,
                   last_owned=guard.last_state.owned, **guard.stats(), **progress(output))
            raise
        finally:
            code = child.returncode if child.returncode is not None else finish_own(child)
            reserve = min(reserve, guard.last_state.free)
            peak = max(peak, guard.last_state.owned)
            report("child_exit", code=code, seconds=time.monotonic()-start,
                   peak=peak, reserve=reserve, **guard.stats())
    return peak, finished-start

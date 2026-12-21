"""Per-UUID LECS handoff. No signals, CUDA imports, or peer process management.

LOCK ORDER: clients acquire all gpuN.lock in ascending order, then wait for
each gpu-reserve/N.gate. The local standby service holds N.gate while it has
a context, and only probes gpuN.lock NONBLOCKING. A crashed client drops its
locks. Unconfigured research workspaces retain the original V3 behaviour.
"""
import argparse
from contextlib import ExitStack, contextmanager
import ctypes as c
from dataclasses import replace
import fcntl
import json
import os
from pathlib import Path
import time

from experiments.E4_27_binding.capacity import Device, MIB, checked, signature
from scripts.gpu_priority import has_turn, ready


def available(control, index, state):
    """For ranking only. Never admit using an estimate, even if metadata is stale."""
    path = control / "gpu-reserve" / f"{index}.json"
    try:
        info = json.loads(path.read_bytes())
    except FileNotFoundError:
        return state
    if (info["state"] != "standby" or info["uuid"] != state.uuid or
            not 0 <= time.time() - info["time"] <= 4):
        return state
    for pid, start, status, used in state.peers:
        if ((pid, start) == (info["pid"], info["start"]) and start > 0
                and 0 < used < 2**40 and status not in ("Z", "X")
                and signature(pid)[0] == start):
            return replace(state, free=state.free+used,
                           peers=tuple(row for row in state.peers if row[0] != pid))
    return state


def released(control, index, deadline):
    """Call only under the project card lock. The daemon destroys its own context."""
    root = control / "gpu-reserve"
    if not root.is_dir():
        return True
    with (root / f"{index}.gate").open("a") as gate:
        while time.monotonic() < deadline:
            try:
                fcntl.flock(gate, fcntl.LOCK_EX | fcntl.LOCK_NB)
                return True
            except BlockingIOError:
                time.sleep(.025)
    return False


@contextmanager
def try_locks(control, cards):
    """All-or-none, no waiting with just a subset of a requested pair."""
    if tuple(sorted(set(cards))) != tuple(cards) or not cards or not set(cards) <= {0, 1}:
        raise ValueError("use 0, 1 or 0,1")
    with ExitStack() as stack:
        files = []
        for i in cards:
            lock = stack.enter_context((control/f"gpu{i}.lock").open("a"))
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                stack.close()
                yield ()
                return
            files.append(lock)
        yield tuple(files)


def acquire(control, devices, need, wait, rank, seconds, task):
    """Use the same V3 READY queue as native jobs. need includes headroom."""
    cards = sorted(devices)
    tag = os.getenv("LECS_PRIORITY", "")
    deadline = time.monotonic()+wait
    with ready(control, task, tag, rank, need, seconds, cards) as ticket:
        while time.monotonic() < deadline:
            tick = time.monotonic()
            projected = {i: available(control, i, devices[i].sample()).free for i in cards}
            if all(projected[i] >= need and has_turn(control, ticket, i, projected[i])
                   for i in cards):
                with try_locks(control, cards) as locks:
                    if locks and all(released(control, i, deadline) for i in cards):
                        actual = {i: devices[i].sample().free for i in cards}
                        if (all(actual[i] >= need and has_turn(control, ticket, i, actual[i])
                                for i in cards) and time.monotonic() < deadline):
                            # The live ticket closes before executing the first command.
                            return tuple(os.dup(lock.fileno()) for lock in locks)
            time.sleep(max(0., min(deadline, tick+1.)-time.monotonic()))
    raise SystemExit(75)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cards", required=True, choices=("0", "1", "0,1"))
    parser.add_argument("--need-mib", type=int, required=True)
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--wait", type=int, default=7200)
    parser.add_argument("--estimate", type=int, required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    cmd = args.command
    if not cmd or cmd[0] != "--" or len(cmd) < 2 or not 0 < args.wait <= 7200:
        parser.error("supply -- COMMAND [args...] and bounded wait")
    control = Path(os.environ["W"])/"workspace/research_control"
    uuids = dict(item.split("=", 1) for item in os.environ["LECS_DEVICES"].split(","))
    lib = c.CDLL("libnvidia-ml.so.1")
    checked(lib.nvmlInit_v2())
    try:
        devices = {int(s): Device(lib, int(s)) for s in args.cards.split(",")}
        if any(dev.uuid != uuids[str(i)] for i, dev in devices.items()):
            raise ValueError("GPU identity changed")
        fds = acquire(control, devices, args.need_mib*MIB, args.wait,
                      args.rank, args.estimate, args.task)
    finally:
        checked(lib.nvmlShutdown())
    # exec preserves the lock for the foreground command even if the caller exits.
    for fd in fds:
        os.set_inheritable(fd, True)
    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(dev.uuid for dev in devices.values())
    print(json.dumps(dict(task=args.task, cards=list(devices), utc=time.time())), flush=True)
    os.execvp(cmd[1], cmd[1:])


if __name__ == "__main__":
    main()

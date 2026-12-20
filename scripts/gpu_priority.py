"""Expiring claims and live READY tickets for participating LECS launchers.

No CUDA context or GPU memory. Claim history is append-only. Closed and stale
tickets retain their original contents. Only local project locks are used.
"""
from contextlib import contextmanager, ExitStack
import fcntl
import json
import math
import os
from pathlib import Path
import re
import sys
import time
from uuid import uuid4


@contextmanager
def records(control):
    root = control / "lecs-priority"
    root.mkdir(mode=0o700, exist_ok=True)
    with (root/"order.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield root


def valid(tag):
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", tag):
        raise ValueError("invalid session label")


def current(root, now):
    claims = {}
    for p in sorted(root.glob("claim_*.json")):
        event = json.loads(p.read_text())
        if event["until"] <= now or (root/("end_"+event["tag"]+".json")).exists():
            continue
        for slot in event["cards"]:
            if slot in claims:
                raise ValueError("overlapping priority records")
            claims[slot] = event["tag"]
    return claims


def permitted(control, index, tag):
    with records(control) as root:
        owner = current(root, time.time()).get(index)
        return owner is None or tag == owner


def _live(root):
    """Read under order.lock. A separate open file description probes each lease."""
    waiting = []
    for path in root.glob("ready_*.json"):
        with path.open("r+") as lease:
            try:
                fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                waiting.append(json.load(lease))
            else:
                # The owner died, possibly halfway through registration. Keep
                # even a partial record, but never let it block another job.
                path.rename(root / ("stale_" + path.name))
    return sorted(waiting, key=lambda row: (row["rank"], row["seconds"], row["order"]))


@contextmanager
def ready(control, task, tag, rank, need, seconds, cards):
    """Keep one ticket live until allocation or cancellation, without a service."""
    if tag != "":
        valid(tag)
    if not isinstance(task, str) or task in ("", ".", "..") or Path(task).name != task:
        raise ValueError("run directory name required")
    if type(rank) is not int or not 0 <= rank <= 3:
        raise ValueError("priority must be P0 through P3")
    if type(need) is not int or need <= 0:
        raise ValueError("memory estimate must be positive integer bytes")
    if type(seconds) not in (int, float) or not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("positive estimated seconds required")
    cards = list(cards)
    if not cards or any(type(i) is not int or i not in (0, 1) for i in cards):
        raise ValueError("approved indices required")
    ticket = uuid4().hex
    with ExitStack() as stack:
        with records(control) as root:
            waiting = _live(root)
            if any(row["task"] == task for row in waiting):
                raise ValueError("run already queued")
            # Serialize arrival order even when timestamps coincide or UTC steps back.
            order = 1 + max((row["order"] for row in waiting), default=0)
            row = dict(ticket=ticket, task=task, tag=tag, rank=rank, need=need,
                       seconds=seconds, cards=sorted(set(cards)), start=time.time(), order=order)
            path = root / f"ready_{ticket}.json"
            lease = stack.enter_context(path.open("x"))
            fcntl.flock(lease, fcntl.LOCK_EX)
            print(json.dumps(row), file=lease, flush=True)
        try:
            yield ticket
        finally:
            with records(control) as root:
                path.rename(root / ("closed_" + path.name))


def companion_slots(control, ticket, available):
    """Two-card matching. Preserve space for the highest other feasible task.

    A recommendation only. Admission still reacquires the card lock and checks
    live priority and memory immediately before starting each child.
    """
    with records(control) as root:
        owners = current(root, time.time())
        for row in _live(root):
            if row["ticket"] == ticket:
                continue
            possible = {i for i in row["cards"] if available.get(i, 0) >= row["need"]
                        and (i not in owners or row["tag"] == owners[i])}
            if possible:
                return possible
    return set()


def has_turn(control, ticket, index, available):
    """Caller holds the card lock and supplies free bytes less dynamic variation."""
    if type(index) is not int or index not in (0, 1):
        raise ValueError("unknown card")
    if type(available) not in (int, float) or not math.isfinite(available):
        raise ValueError("invalid available bytes")
    with records(control) as root:
        owner = current(root, time.time()).get(index)
        for row in _live(root):
            if (index in row["cards"] and row["need"] <= available
                    and (owner is None or row["tag"] == owner)):
                return row["ticket"] == ticket
        return False


def claim(control, tag, cards, until):
    valid(tag)
    now = time.time()
    if not now < until <= now+86400 or not cards or not set(cards) <= {0, 1}:
        raise ValueError("bounded window on approved indices required")
    event = dict(tag=tag, cards=sorted(set(cards)), start=now, until=until, scope="lecs-queue-only")
    with records(control) as root:
        if set(cards).intersection(current(root, now)):
            raise ValueError("priority already claimed")
        with (root/("claim_"+tag+".json")).open("x") as f:
            print(json.dumps(event), file=f)
    return event


def release(control, tag):
    valid(tag)
    with records(control) as root:
        if not (root/("claim_"+tag+".json")).is_file():
            raise ValueError("unknown reservation")
        with (root/("end_"+tag+".json")).open("x") as f:
            print(json.dumps(dict(tag=tag, end=time.time())), file=f)


def main(base, argv):
    action, *args = argv
    if action == "claim" and len(args) >= 3:
        print(claim(base, args[0], list(map(int, args[2:])), int(args[1])))
    elif action == "release" and len(args) == 1:
        release(base, args[0])
    elif action == "status" and len(args) <= 1:
        with records(base) as folder:
            print(current(folder, time.time()))
    elif action == "permitted" and len(args) in (1, 2) and args[0] in ("0", "1"):
        print(permitted(base, int(args[0]), args[1] if len(args) == 2 else ""))
    elif action == "ready" and not args:
        with records(base) as folder:
            waiting = _live(folder)
        print(json.dumps(waiting))
    else:
        raise ValueError("unknown action")


if __name__ == "__main__":
    main(Path(os.environ["W"])/"workspace/research_control", sys.argv[1:])

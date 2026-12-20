"""Expiring queue priority for this project's participating launchers only.

No CUDA context or GPU memory. Scheduling records are append-only. No effect on
other accounts or tools that do not implement this cooperative project protocol.
"""
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import re
import sys
import time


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
    else:
        raise ValueError("unknown action")


if __name__ == "__main__":
    main(Path(os.environ["W"])/"workspace/research_control", sys.argv[1:])

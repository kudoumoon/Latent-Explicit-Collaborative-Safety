"""One bounded, predeclared LECS job. No service, no unattended retries.

Run via goal_run.sh series gen 0 5, series video 0 1 or series codec 0 0.
Each stage is a new immutable run. Parent owns the device lock and never uses CUDA.
"""
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
import ctypes as c
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time
import traceback

from experiments.E4_27_binding.capacity import checked, report
from experiments.E4_29_increment.run import check, digest
from scripts.goal_gpu import select, verify
from scripts.gpu_allocation import Conflict, Continuity, LiveDevice, supervise
from scripts.series_check import fingerprint, verify_outputs

STAGES = {"gen": "E4_38_reread", "video": "E4_38_reread", "codec": "E4_44_codec_null"}
MODULES = {"gen": "experiments.E4_38_reread.run",
           "video": "experiments.E4_38_reread.decode",
           "codec": "experiments.E4_44_codec_null.run"}
LIMITS = {"gen": 6, "video": 2, "codec": 1}
FIRST_STOP = "affdb44b56f27d15d7f1454dc6550f22e5cd119d900f9f7a8885f49f575534b9"
ROUTE_PIN = "f5aa4e7a5648733a3cfd8c675a3b1cd801c3213c8a79bcf2e1fe3172f367d62d"
PACKAGE = "19e97fd5a8c385b961313b783133879fb2e1023f66f8d3e282da27dfd4e8c2bd"
HANDOFF = 60.


def utc():
    return time.strftime("%FT%TZ", time.gmtime())


def put(path, value):
    with path.open("x") as f:
        print(value, file=f)


def store(path, raw):
    with path.open("xb") as f:
        f.write(raw)


def get(path):
    return path.read_text().strip()


def command(*args):
    return subprocess.check_output(args, timeout=20)


def budget(family, i):
    check(family in LIMITS and 0 <= i < LIMITS[family], "part out of range")
    return 2361 if (family, i) == ("gen", 0) else 2400


def args_for(family, i):
    return [MODULES[family]] + ([] if family == "codec" else [str(i)])


def history(folder, family, first, allowed):
    """No unregistered predecessor, duplicate shard, running job or silent retry."""
    finished, old_stops = set(), set()
    upstream = {}
    spent = 0.
    for path in sorted(folder.glob("run_*")):
        line = shlex.split(get(path/"command"))
        check((path/"exit").is_file(), "predecessor still active")
        rc = int(get(path/"exit"))
        if "experiments.E4_38_reread.routes" in line:
            check(rc == 0 and fingerprint(path/"data/requests.jsonl") == ROUTE_PIN,
                  "routes changed")
            continue
        kind = "gen" if family == "video" and MODULES["gen"] in line else family
        check(MODULES[kind] in line, "unrecognized previous run")
        tail = line[line.index(MODULES[kind]):]
        i = 0 if kind == "codec" else int(tail[-1])
        check(0 <= i < LIMITS[kind] and tail == args_for(kind, i), "previous command mismatch")
        raw = (path/"log").read_bytes()
        if rc == 0:
            pin = verify_outputs(path, kind, i)["manifest"]
            check(allowed.get(path.name) == pin, "previous result not pinned")
            if kind != family:
                check(i not in upstream and not path.is_symlink() and not (path/"data").is_symlink(),
                      "duplicate or linked generation")
                upstream[i] = [str((path/"data").resolve(strict=True)), pin]
            else:
                check(i < first and i not in finished, "successful shard cannot restart")
                finished.add(i)
        elif (kind, i) == ("gen", 0) and digest(raw) == FIRST_STOP:
            check(rc == 1 and not any((path/"data").iterdir()), "original stop")
            spent += 39.
        else:
            check(rc == 75 and b'"event": "launch"' not in raw and
                  b'"event": "child_exit"' not in raw and not any((path/"data").iterdir())
                  and allowed.get(path.name) == digest(raw), "unreviewed interruption")
            old_stops.add(path.name)
    check(finished == set(range(first)), "incomplete predecessors")
    if family == "video":
        check(set(upstream) == set(range(LIMITS["gen"])), "incomplete generation set")
        inputs = json.loads(os.environ["LECS_VIDEO_INPUTS"])
        check(inputs == [upstream[i] for i in range(LIMITS["gen"])], "generation input order or pin")
    check(spent == (39. if family in ("gen", "video") else 0.), "unaccounted earlier time")
    return sorted(old_stops)


def environment(family, i):
    env = dict(os.environ)
    if family == "video":
        selected = json.loads(env["LECS_VIDEO_INPUTS"])
        check(len(selected) == 6, "generation sources")
        env["E438_SHARDS"] = json.dumps(selected[3*i:3*i+3])
    return env


def metadata(folder, track, family, i):
    """One set of private importable run records per child."""
    store(folder/"status", command("git", "status", "-sb"))
    store(folder/"commit", command("git", "rev-parse", "HEAD"))
    check(get(folder/"commit") == os.environ["REV"] and not command("git", "status", "--porcelain"),
          "dirty or changed checkout")
    packages = command(sys.executable, "-B", "-c",
                       'import sys, importlib.metadata as m;print(sys.version);'
                       'print(*sorted(f"{d.name}=={d.version}" for d in m.distributions()), sep="\\n")')
    store(folder/"packages", packages)
    check(digest(packages) == PACKAGE, "environment changed")
    store(folder/"devices", command("nvidia-smi", "--format=csv",
          "--query-gpu=index,uuid,name,memory.free,utilization.gpu,driver_version"))
    args = args_for(family, i)
    cmd = [sys.executable, "-B", "-m", "scripts.goal_gpu", "child", *args]
    put(folder/"command", shlex.join(cmd))
    put(folder/"timeout", budget(family, i))
    store(folder/"launch.sh", (track/"start").read_bytes())
    put(folder/"step.json", json.dumps({"family": family, "part": i, "revision": os.environ["REV"]}))
    panel = Path(os.environ["PANEL"])
    check(get(panel/"exit_code") == "0" and fingerprint(panel/"scored/panel.jsonl") ==
          "6f1fb58a867d0d452c73375c18a2b2d4356110026f63047c0a8c1d820bd98d26", "panel drift")
    if family in ("gen", "video"):
        check(os.environ["ROUTES_PIN"] == fingerprint(Path(os.environ["ROUTES"])) == ROUTE_PIN,
              "route drift")
        features = Path(os.environ["FEATURES"])
        check(get(features.parent/"exit") == "0" and
              len((features/"joined.jsonl").read_bytes().splitlines()) == 48, "feature inputs")
    verify()
    return cmd


def monitored(pool, guard, dev, owner, deadline, func, *args):
    if guard is None:
        return func(*args)
    future = pool.submit(func, *args)
    while not future.done():
        guard.poll(dev, owner)
        if time.monotonic() >= deadline:
            raise Conflict("handoff_validation_timeout")
        time.sleep(.1)
    guard.poll(dev, owner)
    if time.monotonic() >= deadline:
        raise Conflict("handoff_validation_timeout")
    return future.result()


def release_window(guard, dev, owner, deadline, minimum_free):
    """Only valid inside one continuous lease, never when acquiring a card."""
    first = None
    while time.monotonic() < deadline:
        state = guard.poll(dev, owner)
        now = time.monotonic()
        if guard.ready(state) and state.free >= minimum_free:
            first = now if first is None else first
            if now-first >= 2 and now < deadline:
                return
        else:
            first = None
        time.sleep(.1)
    raise Conflict("handoff_idle_timeout")


def record_exit(track, folder, code):
    for path in (folder, track):
        put(path/"end", utc())
        put(path/"exit", code)


def partition(parent, base, i):
    track = parent.with_name(parent.name+"p"+str(i))
    track.mkdir()
    (track/"once").mkdir()
    store(track/"start", (parent/"start").read_bytes())
    now = datetime.now(timezone.utc)
    folder = base/now.strftime("run_%Y%m%d_%H%M%S_%f")
    folder.mkdir()
    (folder/"data").mkdir()
    put(track/"runs", folder)
    with (parent/"runs").open("a") as f:
        print(folder, file=f)
    put(folder/"start", utc())
    return track, folder


def stage_loop(parent, base, devices, family, first, last, max_wait):
    dev = guard = lock = owner = deadline = None
    wall = time.monotonic()
    spent_wait = 0.
    waiting_since = None
    completed, launched = [], []
    reason = "completed"
    try:
        with ThreadPoolExecutor(max_workers=1) as executor:
            for i in range(first, last+1):
                track, folder = partition(parent, base, i)
                report("partition", family=family, index=i, run=folder.name)
                rc = 1
                try:
                    with (folder/"log").open("x", buffering=1) as log, redirect_stdout(log):
                        cmd = monitored(executor, guard, dev, owner, deadline, metadata,
                                        folder, track, family, i)
                        if guard is None:
                            then = waiting_since = time.monotonic()
                            dev, slot, lock = select(devices, then+max_wait-HANDOFF*(last-first))
                            guard = Continuity(slot)
                            initial_free = slot.free
                            monitored(executor, guard, dev, None, time.monotonic()+10, verify)
                        else:
                            release_window(guard, dev, owner, deadline, initial_free)
                        wait = time.monotonic()-waiting_since
                        spent_wait += wait
                        waiting_since = None
                        check(spent_wait <= max_wait, "queue time limit")
                        env = environment(family, i)
                        env.update(CUDA_VISIBLE_DEVICES=dev.uuid, LECS_PARENT=str(os.getpid()),
                                   LECS_LIMIT_GIB=str(guard.policy.allocator), TRACK=str(track),
                                   E4_OUT=str(folder/"data"))
                        if deadline and time.monotonic() >= deadline:
                            raise Conflict("handoff_timeout")
                        launched.append(i)
                        report("launch", card=dev.index, uuid=dev.uuid, shared=guard.policy.shared,
                               timeout=budget(family, i), wait=wait, args=args_for(family, i),
                               allocator_gib=guard.policy.allocator, series=True)
                        owner, finished = supervise(dev, guard, cmd, env, budget(family, i),
                                                    folder/"data", log, deadline)
                        deadline = finished+HANDOFF
                        if i == last:
                            # No further computation. Never hold a lock solely for a long CPU audit.
                            guard.poll(dev, owner)
                            lock.close()
                            lock = None
                            proof = verify_outputs(folder, family, i)
                        else:
                            waiting_since = finished
                            proof = monitored(executor, guard, dev, owner, deadline,
                                              verify_outputs, folder, family, i)
                        report("files_verified", **proof)
                        put(folder/"verified.json", json.dumps(proof))
                        completed.append(i)
                        rc = 0
                except SystemExit as exc:
                    if exc.code == 75:
                        rc = 75
                    raise
                except BaseException:
                    with (folder/"log").open("a") as f:
                        traceback.print_exc(file=f)
                    raise
                finally:
                    record_exit(track, folder, rc)
                report("verified", family=family, index=i, **proof)
    except BaseException as error:
        reason = ("queue_timeout" if isinstance(error, SystemExit) and error.code == 75
                  else str(error) if isinstance(error, Conflict) else type(error).__name__)
        raise
    finally:
        if lock:
            lock.close()
        end = time.monotonic()
        if waiting_since is not None:
            spent_wait += end-waiting_since
        report("series_end", elapsed=end-wall, admission_and_handoffs=spent_wait,
               completed=completed, launch_attempts=launched, reason=reason,
               not_started=[n for n in range(first, last+1) if n not in launched])


def main(family, start, stop):
    first, last = int(start), int(stop)
    check(family in LIMITS and 0 <= first <= last < LIMITS[family], "finite series")
    parent = Path(os.environ["TRACK"])
    w = Path(os.environ["W"])
    base = w/"E4 v2/outputs"/STAGES[family]
    base.mkdir(parents=True, exist_ok=True)
    max_wait = int(os.environ["LECS_WAIT"])
    check(0 < max_wait <= 7200 and not (parent/"runs").exists(), "queue bound or reused track")
    # A second series cannot even queue the same work while this one is live.
    with (w/"workspace/research_control"/(STAGES[family]+".series.lock")).open("a") as cohort:
        fcntl.flock(cohort, fcntl.LOCK_EX | fcntl.LOCK_NB)
        stops = history(base, family, first, json.loads(os.environ["LECS_PRIOR"]))
        report("census", family=family, first=first, last=last, old_empty_queues=stops,
               budgets=[budget(family, i) for i in range(first, last+1)])
        lib = c.CDLL("libnvidia-ml.so.1")
        checked(lib.nvmlInit_v2())
        try:
            devices = []
            for item in os.environ["LECS_DEVICES"].split(","):
                i, uuid = item.split("=")
                check(i in ("0", "1") and uuid.startswith("GPU-"), "invalid device")
                devices.append((int(i), LiveDevice(lib, int(i), uuid)))
            stage_loop(parent, base, devices, family, first, last, max_wait)
        finally:
            checked(lib.nvmlShutdown())


if __name__ == "__main__":
    main(*sys.argv[1:])

"""One bounded, predeclared LECS job. No service, no unattended retries.

Run via goal_run.sh series gen 0 5, series video 0 1 or series codec 0 0.
Each stage is a new immutable run. Parent owns the device lock and never uses CUDA.
"""
from dataclasses import replace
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
from scripts.goal_gpu import child_env, devices_from_env, select, verify
from scripts.gpu_plan import profile
from scripts.gpu_allocation import Conflict, Continuity, supervise
from scripts.series_check import fingerprint, verify_outputs
from scripts import write_jobs as jobs

STAGES = {"gen": "E4_38_reread", "video": "E4_38_reread", "codec": "E4_44_codec_null"}
MODULES = {"gen": "experiments.E4_38_reread.run",
           "video": "experiments.E4_38_reread.decode",
           "codec": "experiments.E4_44_codec_null.run"}
LIMITS = {"gen": 6, "video": 2, "codec": 1}
STAGES.update(jobs.STAGE)
MODULES.update(write_probe=jobs.WRITE, display_probe=jobs.DISPLAY,
               write=jobs.WRITE, display=jobs.DISPLAY)
LIMITS.update(write_probe=1, display_probe=1, write=6, display=4)
FIRST_STOP = "affdb44b56f27d15d7f1454dc6550f22e5cd119d900f9f7a8885f49f575534b9"
ROUTE_PIN = "f5aa4e7a5648733a3cfd8c675a3b1cd801c3213c8a79bcf2e1fe3172f367d62d"
PACKAGE = "19e97fd5a8c385b961313b783133879fb2e1023f66f8d3e282da27dfd4e8c2bd"
MIGRATED = 'run_20261220_134254_948953'
MIGRATION_LOG = '849dcb54ed1cad16ceee7baada44ce703b7b1ee3f44ecb5acb2831b6451b9462'
MIGRATION_PARENT = '9a8d07cb319922256ac9dcc62b2ca4277815700a96f622826894aa504f7fd6c0'
MIGRATION_REASON = '35289d80316f79bc4152cb3db5afddeccbc5eed42af504a3c41cadceee5f608f'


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
    if family in ("write_probe", "display_probe"):
        return 900
    if family in ("write", "display"):
        from experiments.E4_50_write_order.formal import SECONDS
        return SECONDS[family]
    return 2361 if (family, i) == ("gen", 0) else 2400


def args_for(family, i):
    if family in ("write_probe", "display_probe"):
        return [MODULES[family], "probe", str(i)]
    if family in ("write", "display"):
        return [MODULES[family], "formal", str(i)]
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
        elif path.name == MIGRATED:
            source = Path(os.environ["W"])/"workspace/incoming/batch38_c0b81f88c4"
            check((kind, i, rc) == ("gen", 0, 1) and get(source/"exit") == "130"
                  and get(path/"commit") == "c0b81f88c4a7e0beab854fb433b7e16c6a667f44"
                  and digest(raw) == MIGRATION_LOG == allowed.get(path.name)
                  and fingerprint(source/"bootstrap.log") == MIGRATION_PARENT
                  and fingerprint(source/"migration.json") == MIGRATION_REASON
                  and raw.rstrip().endswith(b"KeyboardInterrupt")
                  and not any((path/"data").iterdir()), "unverified D02a queue migration")
            old_stops.add(path.name)
        else:
            check(rc == 75 and b'"event": "launch"' not in raw and
                  b'"event": "child_exit"' not in raw and b'"event": "capped"' not in raw
                  and not any((path/"data").iterdir())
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
    step = dict(family=family, part=i, revision=os.environ["REV"])
    if family in jobs.STAGE:
        from experiments.E4_50_write_order.protocol import assets
        assets()
        if family.startswith("display"):
            jobs.upstream(family.endswith("_probe"), verify_files=True)
            step.update(calibration=[*cmd[:5], jobs.CALIBRATE, *args[1:]])
    put(folder/"step.json", json.dumps(step))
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
    lock = None
    wall = time.monotonic()
    spent_wait = 0.
    waiting_since = None
    completed, launched = [], []
    reason = "completed"
    measurement = None
    try:
        for i in range(first, last+1):
            track, folder = partition(parent, base, i)
            report("partition", family=family, index=i, run=folder.name)
            rc = 1
            try:
                with (folder/"log").open("x", buffering=1) as log, redirect_stdout(log):
                    cmd = metadata(folder, track, family, i)
                    env = environment(family, i)
                    plan = profile(family, i)
                    if measurement is not None:
                        plan = replace(measurement, units=plan.units,
                                       seconds=measurement.seconds*plan.units/measurement.units)
                    env = child_env(dict(env, TRACK=str(track)), folder, plan)
                    waiting_since = time.monotonic()
                    dev, slot, lock = select(devices, waiting_since+max_wait-spent_wait,
                                             plan, folder, verify)
                    wait = time.monotonic()-waiting_since
                    spent_wait += wait
                    waiting_since = None
                    guard = Continuity(slot, plan)
                    env["CUDA_VISIBLE_DEVICES"] = slot.uuid

                    def on_start():
                        launched.append(i)
                        report("launch", card=dev.index, uuid=dev.uuid, shared=bool(slot.peers),
                               timeout=budget(family, i), wait=wait, args=args_for(family, i),
                               allocator_bytes=plan.allocator, series=True)

                    options = {}
                    if family in jobs.STAGE and family.startswith("display"):
                        options["successor"] = json.loads(get(folder/"step.json"))["calibration"]
                    peak, seconds = supervise(dev, guard, cmd, env, budget(family, i),
                                              folder/"data", log, on_start, **options)
                    lock.close()
                    lock = None
                    proof = verify_outputs(folder, family, i)
                    seal = json.loads((folder/"data"/("capture.json" if family == "codec"
                                       else "seal.json")).read_bytes())
                    check(0 < seal["allocated"] <= seal["reserved"] <= plan.allocator,
                          "allocator accounting")
                    measurement = plan.measured(seal, peak, seconds, folder.name)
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
    if family in ("write", "display"):
        from experiments.E4_50_write_order.formal import accepted
        accepted()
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
            devices = devices_from_env(lib)
            stage_loop(parent, base, devices, family, first, last, max_wait)
        finally:
            checked(lib.nvmlShutdown())


if __name__ == "__main__":
    main(*sys.argv[1:])

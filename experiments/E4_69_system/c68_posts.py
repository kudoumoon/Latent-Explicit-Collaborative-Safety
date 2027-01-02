"""C68. Independent stop owner and frozen C56 sensor/geometry worker."""
from copy import copy
import csv
import json
from multiprocessing import get_context
import os
from pathlib import Path
import select
import socket
import sys
from time import monotonic_ns, sleep

import numpy as np

from wms.interaction import Request, Interaction
from wms.v4 import Proof
from . import permit as p, t3_audit, t3_posts, v4_replay
from .window import require, write

MODES = ("C24", "H2", "E2")


def send(port, payload):
    data = json.dumps(payload, default=lambda x: x.item(), allow_nan=False).encode()
    require(len(data) < 65536 and port.send(data) == len(data), "atomic packet")


def worker(port, folder, fresh):
    _, plan, jobs, states = p.bridge.prepare(folder, fresh)
    early = [p.pulse.earlier(job) for job in jobs]
    send(port, "ready")
    last = None
    while True:
        order = json.loads(port.recv(65536))
        if order is None:
            break
        token, scene, row, t, q, columns, inject = order
        stage = token[2]
        if stage <= 1:
            scans = [(0., states[row][3])]
        else:
            require(last == (token[:2], scene, row, stage-1, q), "invalid renewal")
        cols = np.asarray(columns)
        i = int(plan["rows"][row, 0])
        z = p.d.ranges(p.sim.read(i, scene, t, cols)[:, :2])
        result, target = p.verify(early[row] if not stage else jobs[row],
                                  states[row], scans, cols, z, stage, t, q)
        last = (token[:2], scene, row, stage, target)
        if inject:
            sleep(.050)
        send(port, [order, [token, result, target, z.tolist()]])


def packet(port, order):
    origin, raw = json.loads(port.recv(65536, socket.MSG_DONTWAIT))
    require(origin == order, "stale packet")
    p.validate(order[0], raw, order[4], len(order[5]))
    return raw


def receive(port, order, active, ticket, cutoff):
    # No partial stream reads. STOP remains armed until a whole proposal is validated.
    raw = None
    selected = None
    remaining = cutoff - monotonic_ns()
    if remaining > 0 and select.select([port], [], [], remaining/1e9)[0]:
        raw = packet(port, order)
        _, ans, nxt, _ = raw
        proof = Proof(active.request.key, ans["state"], "post_suffix", ans["contact"], nxt)
        candidate = copy(active)
        retry = order[0][2] == 0 and proof.state == "UNKNOWN"
        choice = candidate.settle(ticket, proof, timely=True, retry=retry)
        selected = (candidate, choice, "BASE_SCAN" if retry else choice.action)
    stamp = monotonic_ns()
    if selected is not None and stamp < cutoff:
        return (*selected, stamp, False, raw)
    stop = active.settle(ticket, Proof(active.request.key, "UNKNOWN", "expired"), timely=False)
    stamp = monotonic_ns()
    if raw is None:
        require(select.select([port], [], [], 10)[0], "missing late audit")
        raw = packet(port, order)
    return active, stop, "STOP", stamp, True, raw


def control(port, seq, scene, row, key, state, probe, *, inject=False):
    q, order = state[0], state[4]
    active = Interaction(Request(f"posts-{key[0]}", f"{key[1]}-{key[2]}", seq),
                         advisory=False, limit=64)
    trace, paid, lag = [], [], 0
    for stage in range(0 if probe else 1, 4):
        t, window, n = p.slot(stage, q, lag)
        if stage == 0:
            n = probe
        cols = order[:n].tolist()
        p.pulse.permit(paid, t, t+window/1000, cols)
        ticket = active.issue(t, cols)
        armed = monotonic_ns()
        issued = monotonic_ns()
        token = [os.getpid(), seq, stage, issued]
        message = [token, scene, row, t, q, cols, inject]
        send(port, message)
        active, choice, action, stamp, forced, raw = receive(
            port, message, active, ticket, issued + window*p.NS - p.MARGIN)
        paid.append(dict(t=t, q=t+window/1000, cols=cols, stage=stage, armed=armed,
                         raw=raw, window=window, committed=stamp,
                         past_brake=stamp >= issued+round((q-t)*1e9)))
        trace.append(dict(state=choice.state, contact=choice.contact, t=t, q=q, action=action,
                          ms=(stamp-issued)/p.NS, count=n, forced=forced, next_q=choice.until,
                          more=choice.until is not None))
        if active.result:
            require(active.result == choice and not active.committed and
                    active.paid == sum(len(a["cols"]) for a in paid), "terminal")
            return dict(trace=trace, paid=paid, request=active.request.key, committed=False)
        if stage:
            if stage == 1:
                lag = 10 if choice.until == .735 else 25
            q = choice.until
    raise RuntimeError("unclosed movement")


def run(out, folder, fresh, archive, source):
    start, plan, _, states = p.bridge.prepare(folder, fresh)
    keys = plan["rows"].tolist()
    pinned = v4_replay.load(archive, "schedule.json")
    original, _, signals = p.gain.bank(source)
    gates = p.schedule(signals)
    require(keys == original.tolist() == pinned["keys"] and gates == pinned["gates"], "identity")
    widths = {m: t3_posts.sizes(gates)[m] for m in MODES}
    write(out/"sizes.json", dict(keys=keys, widths=widths))
    owner, other = socket.socketpair(type=socket.SOCK_DGRAM)
    child = get_context("spawn").Process(target=worker, args=(other, folder, fresh))
    child.start()
    other.close()
    logs, seq, faults = {}, 0, []
    try:
        require(select.select([owner], [], [], 90)[0] and json.loads(owner.recv(256)) == "ready",
                "worker not ready")
        owner.setblocking(False)
        for b, scene in enumerate(p.sim.BRANCHES):
            logs[scene] = {m: [] for m in MODES}
            for r, key in enumerate(keys):
                shift = (r+b) % len(MODES)
                for m in MODES[shift:] + MODES[:shift]:
                    rec = control(owner, seq, scene, r, key, states[r], widths[m][r])
                    logs[scene][m].append(rec)
                    seq += 1
            print("closed", scene, seq, flush=True)
        write(out/"replay.json", logs)
        for scene, r in (("outward", 1), ("approach", 28)):
            faults.append(control(owner, seq, scene, r, keys[r], states[r],
                                  widths["H2"][r], inject=True))
            seq += 1
        write(out/"faults.json", faults)
    finally:
        if child.is_alive():
            send(owner, None)
        child.join(10)
        owner.close()
    require(child.exitcode == 0, "worker")
    audit(out, folder, fresh)
    p.bridge.ext.evaluate(out, start, plan, logs, p.sim)


def audit(out, folder, fresh):
    t3_audit.posts(out, out, folder, fresh)
    rows = json.loads((out/"replay.json").read_bytes())
    keys = json.loads((out/"sizes.json").read_bytes())["keys"]
    faults = json.loads((out/"faults.json").read_bytes())
    for f, state in zip(faults, ("PASS", "UNKNOWN"), strict=True):
        a, = f["paid"]
        s, = f["trace"]
        require(a["stage"] == 0 and a["raw"][1]["state"] == state and s["forced"]
                and s["action"] == "STOP" and not s["more"] and s["state"] == "UNKNOWN"
                and not s["contact"] and s["count"] == 2, "timeout escape")
    cases = [(scene, i, rec) for scene, group in rows.items()
             for records in group.values() for i, rec in enumerate(records)]
    cases.extend([("outward", 1, faults[0]), ("approach", 28, faults[1])])
    for scene, row, rec in cases:
        for a in rec["paid"]:
            cols = np.asarray(a["cols"])
            z = p.d.ranges(p.sim.read(keys[row][0], scene, a["t"], cols)[:, :2])
            require(np.array_equal(z, a["raw"][3]), "sensor mismatch")
    prior = Path("docs/goal/E4_69/results/c56/charges.csv")
    with prior.open() as stream:
        old = {(r["scene"], r["mode"], int(r["row"])): r for r in csv.DictReader(stream)}
    events = []
    with (out/"charges.csv").open() as stream:
        for r in csv.DictReader(stream):
            scene, arm, i = r["scene"], r["mode"], int(r["row"])
            if r["expired"] == "0":
                require(r == old[scene, arm, i], "C56 drift")
            rec = rows[scene][arm][i]
            for a, s in zip(rec["paid"], rec["trace"], strict=True):
                events.append([scene, arm, i, a["stage"], s["count"], s["ms"], a["window"],
                               s["forced"], a["past_brake"], s["action"], s["state"]])
    write(out/"timing.json", events)


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))

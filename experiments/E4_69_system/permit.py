"""C47. Independent software stop owner, complete physical responses and paid scans."""
from multiprocessing import get_context
from pathlib import Path
import os
import sys
from time import monotonic_ns

import numpy as np

from . import bridge, delayed_scene as sim, gain, pulse, arc
from .renewal import c, d, seg, renew
from .guard import NS, MARGIN
from .window import require, write

ARMS = ('C24', 'E', 'H', 'opposite_H', 'all')


def schedule(rows):
    return {m: [bool(row['q'] < .75 and m != 'C24' and
                     (m == 'all' or row['risk'][m] >= .5)) for row in rows] for m in ARMS}


def slot(stage, q, lag):
    if stage == 0:
        return q-.155, 25, 4
    if stage == 1:
        return q-.125, 125, 64 if q == .75 else 8
    return q-lag/1000, lag, 24


def targets(stage, q):
    if stage == 1 and q < .675:
        return (.735,) if q == .625 else (.735, .70)
    if stage == 2:
        return (.75,)
    return ()


def verify(job, state, scans, cols, z, stage, t, q):
    _, length, axis, past, _, cover = state
    if stage <= 1:
        base = c.infer(job, cols, z)
        status, tag = arc.update(base, arc.revisit(base, job, cols, z), 'gentle')
        if status != 'UNKNOWN' or stage == 0 or q == .75:
            return dict(state=status, contact=bool(tag), more=False), None
    angle = d.THETA[cols]
    scans.append((t, renew.CAMERA+z[:, None]*np.c_[np.sin(angle), np.cos(angle)]))
    for target in targets(stage, q) or (None,):
        result = renew.certify(scans, axis, length, q, target, *cover[q, target],
                               seg.expiry.HALF, bounded_stop=True)
        if result['more']:
            return result, target
        if result['state'] != 'UNKNOWN':
            break
    return result, None


def worker(port, folder, fresh):
    _, _, jobs, states = bridge.prepare(folder, fresh)
    early = [pulse.earlier(job) for job in jobs]
    port.send('ready')
    while True:
        request = port.recv()
        if request is None:
            return
        token, scene, i, r, t, q, cols = request
        stage = token[2]
        if stage <= 1:
            scans = [(0., states[r][3])]
        else:
            require(previous == (token[1], stage-1, q), 'unauthorised request')
        z = d.ranges(sim.read(i, scene, t, cols)[:, :2])
        result, target = verify(early[r] if not stage else jobs[r], states[r], scans,
                                cols, z, stage, t, q)
        previous = (token[1], stage, target)
        port.send((token, result, target, z.tolist()))


def validate(token, response, q, n):
    actual, ans, target, z = response
    require(token == actual and len(z) == n and ans['state'] in ('PASS','REJECT','UNKNOWN')
            and (not ans['contact'] or ans['state'] == 'PASS')
            and (target is not None) == ans['more']
            and (target is None or (target in targets(token[2], q)
                                    and ans['state'] == 'UNKNOWN')), 'reply')
    return ans, target


def control(port, session, seq, scene, i, r, state, probe):
    q, order = state[0], state[4]
    trace, paid = [], []
    lag = 0
    for stage in range(0 if probe else 1, 4):
        t, window, n = slot(stage, q, lag)
        cols = order[:n]
        pulse.permit(paid, t, t+window/1000, cols)
        stop = dict(state='UNKNOWN', contact=False, more=False)
        armed = monotonic_ns()
        issued = monotonic_ns()
        deadline = issued+window*NS
        cutoff = deadline-MARGIN
        token = (session, seq, stage, issued)
        port.send((token, scene, i, r, t, q, cols))
        remaining = cutoff-monotonic_ns()
        response = None
        chosen, nxt = stop, None
        if remaining > 0 and port.poll(remaining/1e9):
            response = port.recv()
            chosen, nxt = validate(token, response, q, n)
        committed = monotonic_ns()
        expired = committed >= cutoff or response is None
        if expired:
            chosen, nxt = stop, None
            committed = monotonic_ns()
        # Drain a late packet only after sealing STOP. It cannot enter the next request.
        if response is None:
            require(port.poll(10), 'missing audit packet')
            response = port.recv()
            validate(token, response, q, n)
        paid.append(dict(t=t, q=t+window/1000, cols=cols.tolist(), stage=stage,
                         armed=armed, raw=response, window=window, committed=committed,
                         past_window=committed >= deadline, past_brake=committed >= issued+round((q-t)*1e9)))
        trace.append(dict(**chosen, t=t, q=q, ms=(committed-issued)/NS, count=n,
                          forced=expired, next_q=nxt))
        if expired or chosen['state'] != 'UNKNOWN' or (stage and nxt is None):
            return dict(trace=trace, paid=paid)
        if stage == 1:
            lag = 10 if nxt == .735 else 25
        if stage:
            q = nxt
    raise RuntimeError('unfinished lease')


def run(out, folder, fresh, source):
    keys, _, rows = gain.bank(source)
    start, plan, _, states = bridge.prepare(folder, fresh)
    require(np.array_equal(plan['rows'], keys), 'registration')
    gates = schedule(rows)
    write(out/'schedule.json', dict(keys=keys.tolist(), gates=gates))
    ctx = get_context('spawn')
    owner, channel = ctx.Pipe()
    child = ctx.Process(target=worker, args=(channel, folder, fresh))
    child.start()
    channel.close()
    logs, seq = {}, 0
    try:
        require(owner.recv() == 'ready', 'worker')
        for scene in sim.BRANCHES:
            logs[scene] = {m: [] for m in ARMS}
            for r, (i, _, _) in enumerate(keys):
                # Rotate order without consulting outcomes.
                j = r % len(ARMS)
                for m in ARMS[j:]+ARMS[:j]:
                    result = control(owner, os.getpid(), seq, scene, int(i), r, states[r], gates[m][r])
                    logs[scene][m].append(result)
                    seq += 1
            print(scene, flush=True)
    finally:
        owner.send(None)
        child.join(10)
        owner.close()
    require(child.exitcode == 0, 'worker exit')
    d.dump(out/'replay.json', logs)
    stats = {}
    for m in ARMS:
        packets = [(p, x) for arms in logs.values() for rec in arms[m]
                   for p, x in zip(rec['paid'], rec['trace'], strict=True)]
        stats[m] = dict(calls=len(packets), paid=sum(len(p['cols']) for p, _ in packets),
                        expired=sum(x['forced'] for _, x in packets),
                        late=sum(p['past_window'] for p, _ in packets),
                        brake=sum(p['past_brake'] for p, _ in packets),
                        slack_ms=min(p['window']-x['ms'] for p, x in packets))
    write(out/'timing.json', stats)
    bridge.ext.evaluate(out, start, plan, logs, sim)


if __name__ == '__main__':
    run(*map(Path, sys.argv[1:]))

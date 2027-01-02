"""C56. One risk-guided preliminary order, frozen full post verification."""
from multiprocessing import get_context
from pathlib import Path
from time import monotonic_ns
import os
import sys

from wms.coordination import decide
from wms.v4 import Proof
from . import permit as p, v4_replay
from .window import require, write


def sizes(gates):
    widths = {'C24': [0]*len(gates['E'])}
    combined = [int(h)+int(e) for h, e in zip(gates['H'], gates['E'], strict=True)]
    for n in (4, 2):
        for m in ('E', 'H', 'opposite_H', 'all'):
            widths[m+str(n)] = [n*int(v) for v in gates[m]]
        widths['either'+str(n)] = [n if count else 0 for count in combined]
    widths['joint'] = [(0, 4, 2)[n] for n in combined]
    return widths


def receive(port, token, q, n, cutoff):
    left = cutoff-monotonic_ns()
    stop = Proof(str(token), 'UNKNOWN', 'expired')
    response = None
    proof = stop
    if left > 0 and port.poll(left/1e9):
        response = port.recv()
        ans, nxt = p.validate(token, response, q, n)
        proof = Proof(str(token), ans['state'], 'post_suffix', bool(ans['contact']), nxt)
    choice = decide(str(token), proof, timely=response is not None)
    committed = monotonic_ns()
    expired = response is None or committed >= cutoff
    if expired:
        choice = decide(str(token), stop, timely=False)
        committed = monotonic_ns()
    if response is None:
        require(port.poll(10), 'missing audit response')
        response = port.recv()
        p.validate(token, response, q, n)
    return choice, committed, expired, response


def control(port, seq, scene, i, r, state, width):
    q, order = state[0], state[4]
    require(width in (0, 2, 4) and (not width or q < .75), 'early window')
    trace, paid, lag = [], [], 0
    for stage in range(0 if width else 1, 4):
        t, window, n = p.slot(stage, q, lag)
        if stage == 0:
            n = width
        cols = order[:n]
        p.pulse.permit(paid, t, t+window/1000, cols)
        armed = monotonic_ns()
        issued = monotonic_ns()
        token = (os.getpid(), seq, stage, issued)
        cutoff = issued + window*p.NS - p.MARGIN
        port.send((token, scene, i, r, t, q, cols))
        choice, committed, expired, response = receive(port, token, q, n, cutoff)
        # A timely but inconclusive preliminary scan leaves the old prefix intact.
        retry = stage == 0 and not expired and choice.state == 'UNKNOWN'
        action = 'BASE_SCAN' if retry else choice.action
        paid.append(dict(t=t, q=t+window/1000, cols=cols.tolist(), stage=stage, armed=armed,
                         raw=response, window=window, committed=committed,
                         past_brake=committed >= issued+round((q-t)*1e9)))
        trace.append(dict(state=choice.state, contact=choice.contact, t=t, q=q, action=action,
                          ms=(committed-issued)/p.NS, count=n, forced=expired, next_q=choice.until,
                          more=choice.until is not None))
        if retry:
            continue
        if choice.until is None:
            return dict(trace=trace, paid=paid)
        if stage == 1:
            lag = 10 if choice.until == .735 else 25
        q = choice.until
    raise RuntimeError('unclosed request')


def run(out, folder, fresh, archive, source):
    start, plan, _, states = p.bridge.prepare(folder, fresh)
    keys = plan['rows'].tolist()
    old = v4_replay.load(archive, 'schedule.json')
    original, _, signals = p.gain.bank(source)
    require(original.tolist() == keys, 'C47 association')
    gates = p.schedule(signals)
    require(keys == old['keys'] and gates == old['gates'], 'C47 gates')
    widths = sizes(gates)
    write(out/'sizes.json', dict(keys=keys, widths=widths))
    ctx = get_context('spawn')
    owner, channel = ctx.Pipe()
    child = ctx.Process(target=p.worker, args=(channel, folder, fresh))
    child.start()
    channel.close()
    logs, seq = {}, 0
    try:
        require(owner.recv() == 'ready', 'worker')
        modes = list(widths)
        for b, scene in enumerate(p.sim.BRANCHES):
            logs[scene] = {m:[] for m in modes}
            for r, (i, _, _) in enumerate(keys):
                j = (r+b) % len(modes)
                for m in modes[j:]+modes[:j]:
                    rec = control(owner, seq, scene, i, r, states[r], widths[m][r])
                    logs[scene][m].append(rec)
                    seq += 1
            print(scene, seq, flush=True)
    finally:
        owner.send(None)
        child.join(10)
        owner.close()
    require(child.exitcode == 0, 'worker exit')
    p.d.dump(out/'replay.json', logs)
    p.bridge.ext.evaluate(out, start, plan, logs, p.sim)


if __name__ == '__main__':
    run(*map(Path, sys.argv[1:]))

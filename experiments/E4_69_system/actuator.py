"""C45. Independent software actuator with an expiring motion permit."""
from multiprocessing import get_context
import os
from pathlib import Path
import select
import socket
import sys
from time import monotonic_ns, sleep

from .guard import MARGIN, TOKEN, NS
from .window import require, write

CASES = ('pass','deny','silence','validator_late','controller_pause','unknown',
         'stale','renew_pass','renew_lost','renew_duplicate','actuator_pause')


def lease(sock, token, issued, due, *, renew=False):
    """Receive a single authorised update on the actuator's own clock."""
    deadline = due-MARGIN
    command = b'S'
    ignored = 0
    while True:
        span = deadline-monotonic_ns()
        if span<=0 or not select.select([sock],[],[],span/1e9)[0]:
            break
        payload = sock.recv(TOKEN.size+2,socket.MSG_DONTWAIT)
        now = monotonic_ns()
        if not (issued<=now<deadline and len(payload)==TOKEN.size+1 and payload[:-1]==token):
            ignored += 1
            continue
        code = payload[-1:]
        if code in (b'P',b'R') and (code!=b'R' or renew):
            command = code
        break
    committed = monotonic_ns()
    if committed>=deadline:
        command = b'S'
    return dict(command=command.decode(),commit=committed,due=due,late=committed>=due,
                ignored=ignored)


def driver(channel, port):
    # A separate command owner. Only this process can cancel its pending stop.
    while True:
        payload = port.recv()
        if payload is None:
            return
        sid,i,freeze = payload
        t = monotonic_ns()+5*NS
        due = t+25*NS
        pending = ('STOP',due)
        armed = monotonic_ns()
        port.send((t,due,armed))
        if freeze:
            sleep(.046)
        a = lease(channel,TOKEN.pack(sid,i,0,t),t,due,renew=True)
        history = [a]
        if a['command']=='R':
            # Renewal represents an externally verified extension of 15 ms.
            pending = ('STOP',due+15*NS)
            a = lease(channel,TOKEN.pack(sid,i,1,due+5*NS),due+5*NS,pending[1])
            history.append(a)
        if a['command']=='P':
            pending = ('PASS',None)
        port.send((history,pending))


def verifier(port):
    while True:
        job = port.recv()
        if job is None:
            return
        token,t,code = job
        sleep(max(0,(t-monotonic_ns())/1e9))
        port.send_bytes(token+code)


def run(out):
    ctx = get_context('spawn')
    owner,remote = ctx.Pipe()
    verifier_in,worker = ctx.Pipe()
    a,b = socket.socketpair(type=socket.SOCK_DGRAM)
    actuator = ctx.Process(target=driver,args=(b,remote))
    process = ctx.Process(target=verifier,args=(worker,))
    actuator.start()
    process.start()
    b.close()
    remote.close()
    worker.close()
    results = []
    try:
        # Warm up both processes without issuing a movement.
        verifier_in.send((bytes(32),0,b'D'))
        require(verifier_in.recv_bytes()==bytes(32)+b'D','worker')
        sid = os.getpid()
        for i,case in enumerate(CASES*10):
            owner.send((sid,i,case=='actuator_pause'))
            t,q,armed = owner.recv()
            token = TOKEN.pack(sid,i,0,t)
            if case!='silence':
                late = case=='validator_late'
                code = b'R' if case.startswith('renew') else {'deny':b'D','unknown':b'U'}.get(case,b'P')
                verifier_in.send((token,t+(40 if late else 1)*NS,code))
                packet = verifier_in.recv_bytes()
                if case=='controller_pause':
                    sleep(.045)
                if case=='stale':
                    packet = TOKEN.pack(sid,i-1,0,t)+b'P'
                a.send(packet)
                if case in ('renew_duplicate','renew_pass'):
                    new = token if case=='renew_duplicate' else TOKEN.pack(sid,i,1,q+5*NS)
                    verifier_in.send((new,q+6*NS,b'P'))
                    a.send(verifier_in.recv_bytes())
            trace,(state,due) = owner.recv()
            results.append(dict(case=case,trial=i//len(CASES),armed=armed,start=t,
                                trace=trace,state=state,stop=due,acknowledged=monotonic_ns()))
    finally:
        owner.send(None)
        verifier_in.send(None)
        actuator.join(10)
        process.join(10)
        owner.close()
        verifier_in.close()
        a.close()
        require(actuator.exitcode==process.exitcode==0,'worker exit')
    write(out/'events.json',results)
    require(all(r['armed']<r['start'] and (r['state']=='STOP' or
                (r['case'] in ('pass','renew_pass') and len(r['trace'])==
                (2 if r['case']=='renew_pass' else 1))) for r in results),'unauthorised movement')
    summary = {}
    for case in CASES:
        rows = [r for r in results if r['case']==case]
        summary[case] = dict(n=len(rows),passed=sum(r['state']=='PASS' for r in rows),
            renewed=sum(len(r['trace'])==2 for r in rows),
            late=sum(any(x['late'] for x in r['trace']) for r in rows),
            worst_slack_ms=min(x['due']-x['commit'] for r in rows for x in r['trace'])/NS)
    write(out/'summary.json',summary)


if __name__=='__main__':
    run(Path(sys.argv[1]))

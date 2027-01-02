"""C41. A prearmed stop belongs to the consumer. Workers cannot extend a lease."""
from multiprocessing import get_context
from pathlib import Path
from time import monotonic_ns, sleep
import json
import os
import select
import socket
import struct
import sys

from .window import require, checked, write
from .receipts import timing

NS = 1_000_000
MARGIN = 2*NS
TOKEN = struct.Struct('!QQQQ')
CMD = struct.Struct('!QQQQQB')
PINS = {
    'e469fused3':'71d214b16ad27d7d4fb8ff1bab20d1e2791ec89222870360b66d110d13912672',
    'e469shortlist1':'3c62e9369d3b8e1e23638f822a3344e8635864449f74fdb54f5459099bc528e1',
}


def admit(packet, expected, now, cutoff):
    return now < cutoff and packet == expected+b'P'


def guard(channel, token, acquisition, reply, brake, dispatch, delay=0):
    """One use. Default STOP pre-exists dispatch. A timely receipt can cancel it."""
    require(acquisition<reply-MARGIN and reply<=brake and len(token)==TOKEN.size,'lease')
    cutoff = reply-MARGIN
    status = 'STOP'
    armed = monotonic_ns()
    require(armed<=acquisition,'not prearmed')
    dispatch()
    if delay:
        sleep(delay)
    ignored = 0
    while True:
        left = cutoff-monotonic_ns()
        if left<=0 or not select.select([channel],[],[],left/1e9)[0]:
            break
        packet = channel.recv(TOKEN.size+2,socket.MSG_DONTWAIT)
        now = monotonic_ns()
        if now>=acquisition and admit(packet,token,now,cutoff):
            status = 'PASS'
            break
        ignored += 1
    done = monotonic_ns()
    if done>=cutoff:
        status = 'STOP'
    return dict(status=status,ignored=ignored,armed_ns=armed,commit_ns=done,
                start_ns=acquisition,cutoff_ns=cutoff,deadline_ns=reply,q_ns=brake,
                after_reply=done>=reply,after_q=done>=brake)


def analysis(archive):
    result,late = {},[]
    for job,pin in PINS.items():
        logs = json.loads(checked((archive/job/'replay.json').read_bytes(),pin))
        for scene,arms in logs.items():
            for name,requests in arms.items():
                d = result.setdefault(job+'_'+name,dict(calls=0,original=0,expiry=0,
                    unchanged=0,extra_stop=0,cancelled=0,charged=0,late_q=0))
                for i,r in enumerate(requests):
                    denied = False
                    trace = r['trace']
                    if r['probe'] and trace[0]['t']!=r['probe']['t']:
                        trace = [r['probe']]+trace
                    for rec,p,(_,n,ms,old) in zip(trace,r['paid'],timing(r),strict=True):
                        window = round((p['q']-p['t'])*1e9)
                        brake = round((rec['q']-p['t'])*1e9)
                        cost = round(ms*NS)
                        require((cost>window)==old,'original deadline')
                        d['calls'] += 1
                        d['original'] += int(old)
                        d['late_q'] += int(cost>=brake)
                        if old:
                            late.append(dict(job=job,scene=scene,arm=name,index=i,
                                             cost=cost,window=window,brake=brake))
                        if denied:
                            d['cancelled'] += 1
                            continue
                        d['charged'] += n
                        if cost>=window-MARGIN:
                            denied = True
                            d['expiry'] += 1
                            d['extra_stop'] += int(not old)
                    d['unchanged'] += int(not denied or r['trace'][-1]['state']=='UNKNOWN')
    return result,late


def injector(channel):
    channel.send(b'ready')
    previous = None
    while True:
        packet = channel.recv(256)
        if packet==b'quit':
            return
        sid,rid,step,start,cost,kind = CMD.unpack(packet)
        token = TOKEN.pack(sid,rid,step,start)
        sleep(max(0,(start-monotonic_ns())/1e9))
        if kind==2:
            require(previous is not None,'stale')
            channel.send(previous+b'P')
        if kind==3:
            # CPU-bound verification cannot monopolise the owner's Python GIL.
            while monotonic_ns()<start+cost:
                pass
        else:
            sleep(max(0,(start+cost-monotonic_ns())/1e9))
        if kind not in (1,2):
            channel.send(token+b'P')
        previous = token


def live(late):
    ctx = get_context('spawn')
    owner,child = socket.socketpair(type=socket.SOCK_DGRAM)
    worker = ctx.Process(target=injector,args=(child,))
    worker.start()
    child.close()
    trials = []
    scenarios = [('normal',NS,10*NS,10*NS,0),('drop',0,10*NS,10*NS,1),
                 ('stale',0,10*NS,10*NS,2),('parent_pause',NS,10*NS,10*NS,0)]
    for x in late:
        scenarios.extend([('late_'+x['arm'],x['cost'],x['window'],x['brake'],3),
                          ('next',NS,10*NS,10*NS,0)])
    try:
        require(select.select([owner],[],[],20)[0] and owner.recv(16)==b'ready','worker init')
        for repeat in range(5):
            for step,(name,cost,window,brake,kind) in enumerate(scenarios):
                start = monotonic_ns()+NS
                token = TOKEN.pack(os.getpid(),repeat,step,start)
                result = guard(owner,token,start,start+window,start+brake,
                    lambda:owner.send(CMD.pack(os.getpid(),repeat,step,start,cost,kind)),
                    delay=.016 if name=='parent_pause' else 0)
                trials.append(dict(repeat=repeat,name=name,work_ns=cost,**result))
                if kind==3:
                    # Leave the expired reply queued for the next step.
                    sleep(max(0,(start+cost+NS-monotonic_ns())/1e9))
    finally:
        owner.send(b'quit')
        worker.join(5)
        owner.close()
        require(worker.exitcode==0,'injector failed')
    return trials


def run(out,archive):
    fees,late = analysis(archive)
    require(len(late)==3 and sum(x['calls'] for x in fees.values())==50506,'scope')
    write(out/'exposure.json',dict(arms=fees,late=late))
    trials = live(late)
    write(out/'guard.json',trials)
    require(all(r['status']=='STOP' or (r['name'] in ('normal','next')
                and r['commit_ns']<r['cutoff_ns']) for r in trials),'late release')


if __name__=='__main__':
    run(*map(Path,sys.argv[1:]))

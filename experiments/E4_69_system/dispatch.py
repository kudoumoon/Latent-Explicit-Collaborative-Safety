"""C44. Time each cached residential purchase in a separate verification process."""
from multiprocessing import get_context
import json
import os
from pathlib import Path
import select
import socket
import sys
from time import monotonic_ns

import numpy as np

from . import corridor as c
from .guard import MARGIN, TOKEN
from .window import require, write

FRAME = 10**9//24
ARMS = {'core':('core',None),'spread':('spread',None),'geometry':('multi_geometry',None),
        'hy':('multi_hy',None),'wrong':('multi_shifted',None),'static':('multi_hy_static',None),
        'split':('multi_hy','always'),'E':('multi_geometry','geometry'),
        'H':('multi_hy','hy'),'wrong_gate':('multi_shifted','shifted'),
        'H_geo':('multi_geometry','hy'),'E_hy':('multi_hy','geometry')}


def worker(channel):
    channel.send(b'ready')
    while True:
        buf = channel.recv(160000)
        if buf==b'quit':
            break
        token = buf[:TOKEN.size]
        meta = np.frombuffer(buf,dtype='<f8',offset=TOKEN.size,count=31)
        n = int(meta[0])
        require(n in (32,64) and len(buf)==TOKEN.size+248+n*(4+360*4),'wire')
        ids = np.frombuffer(buf,dtype='<i4',offset=TOKEN.size+248,count=n)
        z = np.frombuffer(buf,dtype='<f4',offset=TOKEN.size+248+4*n).reshape(360,n)
        d,p = c.physical(z,ids,meta[1:10].reshape(3,3),meta[10:26].reshape(4,4),
                         meta[26:29],meta[29:])
        channel.send(token+d.astype('<f8').tobytes()+p.astype('<i4').tobytes())


def join(a,b):
    mask = a[0]<=b[0]
    return np.minimum(a[0],b[0]),np.where(mask,a[1],b[1])


def receive(channel,token,buf,until):
    channel.send(buf,socket.MSG_DONTWAIT)
    while True:
        left = until-monotonic_ns()
        if left<=0 or not select.select([channel],[],[],left/1e9)[0]:
            return None
        reply = channel.recv(512,socket.MSG_DONTWAIT)
        if reply[:TOKEN.size]!=token:
            continue
        require(len(reply)==TOKEN.size+300,'response')
        return (np.frombuffer(reply,dtype='<f8',count=25,offset=TOKEN.size),
                np.frombuffer(reply,dtype='<i4',offset=TOKEN.size+200))


def check(channel,seq,z,poses,k,motion,plan,mode,split):
    trace = []
    previous = None
    for t,columns in enumerate(plan,1):
        start = monotonic_ns()
        until = start+FRAME-MARGIN
        parts = [columns[:32],columns[32:]] if split and t>1 else [columns]
        current = event = None
        fees = []
        for part,cols in enumerate(parts):
            token = TOKEN.pack(os.getpid(),seq,t*2+part,start)
            meta = np.r_[len(cols),k.ravel(),poses[t].ravel(),poses[0,:3,3],motion]
            buf = (token+meta.astype('<f8').tobytes()+np.asarray(cols,dtype='<i4').tobytes()+
                   z[t][:,cols].astype('<f4',copy=False).tobytes())
            fees.append(len(cols))
            packet = receive(channel,token,buf,until)
            if packet is None:
                break
            current = packet if current is None else join(current,packet)
            if previous is not None:
                event = c.paired(previous,current,t)
            if event is not None or monotonic_ns()>=until:
                break
        done = monotonic_ns()
        expired = done>=until or packet is None
        trace.append(dict(t=t,cost=fees,ms=(done-start)*1.e-6,expired=expired,
                          over_frame=done>=start+FRAME))
        if expired or event is not None:
            break
        previous = current
    return dict(arm=mode,split=split,trace=trace,expired=expired,
                signal=None if expired else event,paid=sum(sum(x['cost']) for x in trace),
                calls=sum(len(x['cost']) for x in trace))


def stats(rows):
    def count(kind,field):
        return sum(bool(x[field]) for x in rows if x['label']==kind)
    return dict(n=len(rows),block=sum(x['label']=='BLOCK' for x in rows),
        alarms=count('BLOCK','signal'),false=count('FREE','signal'),timely=count('BLOCK','timely'),
        early=count('BLOCK','early'),split=sum(x['split'] for x in rows),
        expired=sum(x['expired'] for x in rows),calls=sum(x['calls'] for x in rows),
        columns=sum(x['paid'] for x in rows),
        over_frame=sum(s['over_frame'] for r in rows for s in r['trace']),
        peak_ms=max(s['ms'] for r in rows for s in r['trace']))


def run(out,root,bank,parent):
    plans = c.bookings(bank)
    notes,ledger = [],[]
    ctx = get_context('spawn')
    a,b = socket.socketpair(type=socket.SOCK_DGRAM)
    process = ctx.Process(target=worker,args=(b,))
    process.start()
    b.close()
    try:
        require(select.select([a],[],[],20)[0] and a.recv(16)==b'ready','validator')
        for i,z,poses,k,motion,_,note in c.series(root,bank):
            require(z.dtype==np.float32,'native depth')
            notes.append(note)
            for f,(orders,risk) in plans[i].items():
                arms = ARMS if f!=c.MISSING else {m:(m,None) for m in c.OTHER}
                for name,(policy,gate) in arms.items():
                    split = gate=='always' or (gate is not None and risk[gate]>=.5)
                    r = check(a,len(ledger),z,poses,k,motion,orders[policy],name,split)
                    ledger.append(dict(i=i,fold=f,policy=policy,**r))
            print(i,flush=True)
    finally:
        a.send(b'quit')
        process.join(10)
        a.close()
        require(process.exitcode==0,'verifier')
    require(len(ledger)==16*4*len(ARMS)+24*len(c.OTHER),'cohort')
    write(out/'signals.json',ledger)
    ref = c.loads(parent/'signals.json','2e22dfccf41ea72d2d746581b70410d34f652aa6b7e0881291afd1bb3e5483ab')
    anchors = {(x['i'],x['fold'],x['arm']):x['hits'] for x in ref if x['v']==.1 and x['e']==.01}
    groups = {}
    for r in ledger:
        old = anchors[r['i'],r['fold'],r['policy']]
        note = notes[r['i']]
        x = r['signal']
        if not r['expired']:
            require((x['t'] if x else None)==(old[0]['t'] if old else None),'first alarm')
        timely = bool(x and x['t']+4 in note['issue'])
        r.update(label=note['label'],timely=timely,early=timely and x['lead']>0)
        groups.setdefault(r['fold']+'/'+r['arm'],[]).append(r)
    write(out/'ledger.json',ledger)
    write(out/'summary.json',{name:stats(v) for name,v in groups.items()})


if __name__=='__main__':
    run(*map(Path,sys.argv[1:]))

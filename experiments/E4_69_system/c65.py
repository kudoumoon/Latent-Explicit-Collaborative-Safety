"""Rank once. Materialize the full C53 nominated set. Verify using paid measurements."""
import hashlib
import io
import json
from pathlib import Path
import sys
from time import perf_counter_ns

import numpy as np

from wms.action_budget import prioritize
from wms.direct_recall import HistoryIndex, Movement, first, nominations, project, purchase, FRAMES
from .c64_home import forecast, h, checked, require

BASE = Path('docs/goal/E4_69/results')
NAMES = {'H':'hy','G':'geometry','R':'hy_roll'}


def save(path, value):
    with path.open('x') as f:
        json.dump(value, f, allow_nan=False, separators=(',',':'))


def admission(i, req, snapshot, poses, motion, records):
    # The only reader is the immutable C53 input, bound to its original capture.
    z = req['z']
    z.setflags(write=False)
    require(z.shape==(49,30,52) and z.dtype==np.float32 and
            np.allclose(req['pose'][24:],np.eye(4),atol=1e-8,rtol=0),'unregistered camera')

    def access(identity, slot):
        require(identity==snapshot,'source version')
        f,c = divmod(slot,1560)
        return float(z[FRAMES[f]].flat[c])

    start = perf_counter_ns()
    memory = HistoryIndex(snapshot,req['k'],poses[0,:3,:3],access)
    build = perf_counter_ns()-start
    move = Movement((0.,0.,0.),(*motion,0.),1.)
    base = memory.memory.query(snapshot,move,decision_s=2.)
    require({int(v.key) for v in base.supports}==set(memory.hot),'FIFO drift')
    audit = dict(i=i,depth_bytes=z.nbytes,index_bytes=len(memory.bits),build_ns=build,
                 active=len(memory.hot),valid=sum(int(b).bit_count() for b in memory.bits))
    arms = {}
    for name in ('H','A','last','G','R'):
        slots = nominations(records[NAMES.get(name,'hy')])
        if name=='last':
            slots = [k for k in slots if k//1560==3]
        times = []
        for _ in range(5):
            start = perf_counter_ns()
            found,absent = memory.recall(snapshot,slots,None if name=='A' else access,move)
            times.append(perf_counter_ns()-start)
        require((name=='A' or not absent) and len(found)+len(absent)==len(set(slots)), 'admission')
        audit[name] = dict(slots=slots,live=[x.slot for x in found if x.status=='live'],
                           restored=[x.slot for x in found if x.status=='indexed'],
                           absent=absent,ns=times)
        arms[name] = found
    require(memory.memory.query(snapshot,move,decision_s=2.)==base,'leaked action')
    return arms,audit


def execute(i, name, cues, width, core, mapped, zs, poses, k, motion):
    key = f'{i}/{name}/{width}'
    memory = h.SpatialMemoryV4()
    prev = hint = None
    log = []
    for t in range(1,18):
        main = core[t-1] if width==40 else []
        repeat = h.reproject(hint,poses[t],k)
        proposal = project(cues,motion,t,poses[0,:3,3],poses[t],k)
        base = None
        if name in ('plus','fieldH','fieldG'):
            family = 'G' if name=='fieldG' else 'H'
            base = prioritize(main,1.,mapped[family][t-1],repeat)[0][len(main):]
        cols = purchase(main,proposal,repeat,continuous=base)
        require(len(set(cols))==len(cols) and (len(cols)==width or name=='plus'),'cost')
        z = zs[t][:,cols]
        prev,hint,decision,arrivals,ref = h.observe(memory,key,t,z,cols,poses[t],k,
                                                     poses[0,:3,3],motion,prev)
        require((decision.action=='WARN')==bool(arrivals),'witness')
        log.append(dict(t=t,cols=cols,proposals=proposal,repeat=repeat,
                        digest=hashlib.sha256(z.tobytes()).hexdigest(),proof=ref))
        if ref:
            break
    return dict(i=i,name=name,width=width,steps=log)


def run(out, root, bank, sealed):
    prep = Path((bank/'e469prepare2/run').read_text().strip())
    inventory = checked((prep/'inventory.sha256').read_bytes(),
                        'da5f9b79d4654747ba25b9b2866b04be16dcc58317c6614355dada5cc3a8712b')
    inputs = {line[66:]:line[:64] for line in inventory.decode().splitlines()}
    manifest = json.loads((BASE/'c53/jobs.json').read_bytes())
    pins = next(j['files'] for j in manifest['runs'] if j['mode']=='v2')
    cases = json.loads(checked((sealed/'sealed.json').read_bytes(),pins['sealed.json']))
    windows = h.c.bookings(bank)
    scores = {}
    signals = {}
    for i in sorted(map(int,cases)):
        file = f'pred{i}.npz'
        with np.load(io.BytesIO(checked((sealed/file).read_bytes(),pins[file]))) as data:
            signals[i] = json.loads(data['record'].item())
            scores[i] = {n:signals[i][k]['probability'] for n,k in NAMES.items()}
    ranks = []
    for i in sorted(scores)[::2]:
        require(i%2==0 and i+1 in scores,'history pairing')
        ranks.append(dict(pair=i//2,risks=[scores[i],scores[i+1]],
                          first={n:i+first([scores[i][n],scores[i+1][n]]) for n in NAMES}))
    save(out/'rank.json',ranks)
    # Process histories in pairs. No selected request has access to its sibling's measurements.
    streams = {}
    orders, audits = [],[]
    for record in h.c.series(root,bank):
        i = record[0]
        if i not in scores:
            continue
        streams[i] = record[:5]
        if i%2==0:
            continue
        lead = next(x['first']['H'] for x in ranks if x['pair']==i//2)
        history_digest = None
        for j in (lead,lead^1):
            _,zs,poses,k,motion = streams.pop(j)
            fold = cases[str(j)]['fold']
            file = f'requests/{j:03}.npz'
            start = perf_counter_ns()
            with np.load(io.BytesIO(checked((prep/file).read_bytes(),inputs[file]))) as f:
                req = dict(f)
            load_ns = perf_counter_ns()-start
            require(np.array_equal(req['k'],k) and np.allclose(req['action'],req['basis']@motion),
                    'registration')
            digest = hashlib.sha256(req['z'].tobytes()+poses[0].tobytes()+k.tobytes()).hexdigest()
            require(history_digest in (None,digest),'sibling history')
            history_digest = digest
            arms,audit = admission(j,req,digest,poses,motion,signals[j])
            audit.update(load_ns=load_ns,blob_bytes=(prep/file).stat().st_size,snapshot=digest)
            audits.append(audit)
            file = f'pred{j}.npz'
            with np.load(io.BytesIO(checked((sealed/file).read_bytes(),pins[file]))) as f:
                _,mapped = forecast(f,fold,poses,motion,k)
            arms.update(fieldG=(),fieldH=(),plus=arms['H'])
            for width in (40,8):
                for name,cues in arms.items():
                    orders.append(execute(j,name,cues,width,windows[j][str(fold)][0]['core'],
                                          mapped,zs,poses,k,motion))
        print('pair',i//2,flush=True)
    require(not streams and len(orders)==256,'panel')
    save(out/'orders.json',orders)
    save(out/'admitted.json',audits)


def grade(out,root,bank):
    orders = json.loads((out/'orders.json').read_bytes())
    old = checked((BASE/'c64/home.json').read_bytes(),
                  '1525a837e1d7569cc30916cd8c5b2b57bc02bcda134c9f13728dd96837998de5')
    control = {(r['i'],r['width'],'field'+r['arm'][1]):r for r in json.loads(old)
               if r['feedback'] and r['arm'] in ('8H','8G')}
    results = []
    for i,zs,poses,k,motion,_,note in h.c.series(root,bank):
        for r in orders:
            if r['i']!=i:
                continue
            prev = None
            trace = []
            width = r['width']
            for t,step in enumerate(r['steps'],1):
                cols = step['cols']
                z = zs[t][:,cols]
                require(hashlib.sha256(z.tobytes()).hexdigest()==step['digest'],'reacquisition')
                now = h.c.physical(z,cols,k,poses[t],poses[0,:3,3],motion)
                ref = h.c.paired(prev,now,t) if t>1 else None
                require(ref==step['proof'] and (not ref or t==len(r['steps'])),'unpaid proof')
                projected = step['proposals']
                trace.append(dict(extra=cols[width-8:],repeat=step['repeat'],
                                  visible=len(projected),
                                  covered=sum(col in cols for _,col in projected)))
                prev = now
            tick = t if ref else None
            require(tick or t==17,'stopping')
            if r['name'].startswith('field'):
                prev_run = control[i,width,r['name']]
                require(prev_run['tick']==tick and [x['extra'] for x in trace]==
                        [x[0] for x in prev_run['trace']],'C64 discrepancy')
            results.append(dict(i=i,arm=r['name'],width=width,truth=note['label'],trace=trace,
                                paid=sum(len(x['cols']) for x in r['steps']),tick=tick,ref=ref,
                                timely=bool(tick and tick+4 in note['issue'])))
    require(len(results)==len(orders),'grading')
    save(out/'home.json',results)


if __name__=='__main__':
    run(*map(Path,sys.argv[1:]))
    grade(*map(Path,sys.argv[1:4]))

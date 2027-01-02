"""C64. Closed-loop V4 replay from sealed C53 fields. Only purchased rays enter memory."""
import hashlib
import io
import json
from pathlib import Path
import sys

import numpy as np

from wms.action_budget import prioritize
from .t3_link import SOURCES, SEEDS, h, checked, require, write, bands, proximity

ARMS = [r+s for r in 'GH4' for s in 'GH'] + ['8G','8H','0G','XX','RH']


def forecast(data, fold, pose, motion, k):
    signals = json.loads(data['record'].item())
    scores = {n: signals[name]['probability'] for n,name in SOURCES.items()}
    scores.update({'R': signals['hy_roll']['probability'], '0': 0., '4': .5, '8': 1.})
    maps = {}
    for name, source in SOURCES.items():
        maps[name] = np.zeros((17,624))
        for seed in SEEDS:
            key = f'{fold}_{seed}_{source}'
            x = data[key]
            mass, vote = data[key+'_mass']
            kernel = proximity(x, pose[0,:3,:3], motion)
            for t in range(1,18):
                weight = mass*vote*kernel[t+3:].max(0)
                maps[name][t-1] += bands.raster(bands.position(x,t), k,
                                                np.linalg.solve(pose[t],pose[0]), weight)
    return scores, maps


def run(out, root, bank, sealed):
    jobs = json.loads(Path('docs/goal/E4_69/results/c53/jobs.json').read_bytes())['runs']
    pins = next(j['files'] for j in jobs if j['mode']=='v2')
    cases = json.loads(checked((sealed/'sealed.json').read_bytes(),pins['sealed.json']))
    bookings = h.c.bookings(bank)
    rows = []
    for i,zs,poses,k,motion,_,_ in h.c.series(root,bank):
        if str(i) not in cases:
            continue
        fold = cases[str(i)]['fold']
        windows,_ = bookings[i][str(fold)]
        file = f'pred{i}.npz'
        with np.load(io.BytesIO(checked((sealed/file).read_bytes(),pins[file]))) as data:
            scores, maps = forecast(data,fold,poses,motion,k)
        for width in (40,8):
            for feedback in (True,False):
                for arm in ARMS:
                    key = f'{i}/{width}/{int(feedback)}/{arm}'
                    risk = scores[arm[0]]
                    memory = h.SpatialMemoryV4()
                    previous = hint = None
                    steps = []
                    for t in range(1,18):
                        core = windows['core'][t-1] if width==40 else []
                        repeat = h.reproject(hint,poses[t],k) if feedback else None
                        state = hint.strength if hint else 'missing'
                        cols, aimed, quota, paid = prioritize(core,risk,maps[arm[1]][t-1],repeat)
                        require(len(cols)==len(set(cols))==width,'billing')
                        z = zs[t][:,cols]
                        previous,hint,d,js,ref = h.observe(memory,key,t,z,cols,poses[t],k,
                                                            poses[0,:3,3],motion,previous)
                        require((d.action=='WARN')==bool(js),'proof')
                        steps.append(dict(cols=cols,aimed=aimed,repeat=repeat,paid=paid,
                                          state=state,arrivals=js,ref=ref,
                                          sha=hashlib.sha256(z.tobytes()).hexdigest()))
                        if js:
                            break
                    rows.append(dict(i=i,width=width,feedback=feedback,arm=arm,risk=risk,
                                     quota=quota,steps=steps))
        print(i,flush=True)
    require(len(rows)==16*4*len(ARMS),'panel')
    write(out/'orders.json',rows)


def score(out,root,bank):
    rows = json.loads((out/'orders.json').read_bytes())
    results = []
    for i,zs,poses,k,motion,_,note in h.c.series(root,bank):
        for r in rows:
            if i!=r['i']:
                continue
            previous = None
            for t,item in enumerate(r['steps'],1):
                cols = item['cols']
                z = zs[t][:,cols]
                require(hashlib.sha256(z.tobytes()).hexdigest()==item['sha'],'payment')
                now = h.c.physical(z,cols,k,poses[t],poses[0,:3,3],motion)
                ref = h.c.paired(previous,now,t) if t>1 else None
                require(ref==item['ref'] and (not ref or t==len(r['steps'])),'replay')
                previous = now
            tick = t if ref else None
            require(t==17 or tick,'early termination')
            result = {a:b for a,b in r.items() if a!='steps'}
            steps = r['steps']
            result.update(truth=note['label'],tick=tick,timely=bool(tick and t+4 in note['issue']),
                          columns=t*r['width'],ref=ref,trace=[
                              [x['cols'][-8:],x['aimed'],x['state'] if x['paid'] else None]
                              for x in steps])
            results.append(result)
    require(len(results)==len(rows),'keys')
    with (out/'home.json').open('x') as f:
        json.dump(results,f,allow_nan=False,separators=(',',':'))


if __name__=='__main__':
    output,root,bank,sealed = map(Path,sys.argv[1:])
    run(output,root,bank,sealed)
    score(output,root,bank)

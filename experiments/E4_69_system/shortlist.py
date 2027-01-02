"""C40. Separate forecasting the need for a probe from retaining paired columns."""
import json
import sys
from pathlib import Path

import numpy as np

from . import bridge, coalition, gain, pulse, receipts
from .window import checked, require, write

PIN = 'f3a0382a690bba31ae1cf06322f8d637ffabc8263b07047cb7205ed86aca2aae'


def offers(score, estimates):
    h, e = score['H']>=.5,score['E']>=.5
    return dict(raw_H=h,raw_E=e,wrong=score['opposite_H']>=.5,
                both=h and e,either=h or e,
                length=estimates['length']>.5,physical=estimates['physical']>.5)


def schedule(rows,ranking):
    require([r['key'] for r in rows]==ranking['keys'] and
            ranking['early']==[i for i,r in enumerate(rows) if r['q']<.75],'requests')
    result = {m:[['recent',m] for _ in rows] for m in ('first_arc','near_span','fixed0246')}
    for j,r in enumerate(ranking['early']):
        values = {m:v['predicted'][j] for m,v in ranking['results']['all_probe']['models'].items()}
        for m,yes in offers(rows[r]['risk'],values).items():
            if m not in result:
                result[m] = [['recent','arc'] for _ in rows]
            if yes:
                result[m][r][0] = 'combo'
    return result


def select(mode,first,second):
    require(first['cols']==second['cols'],'alignment')
    if mode=='fixed0246':
        return np.arange(0,8,2)
    if mode=='near_span':
        ids = coalition.SETS
        rank = np.argsort(np.argsort(bridge.d.THETA[np.array(second['cols'])],kind='stable'))
        span = np.diff(np.sort(rank[ids],axis=1),axis=1).prod(1)
        count = (np.asarray(second['z'])[ids]<2.).sum(1)
        return ids[np.lexsort((np.arange(len(ids)),-span,-count))[0]]
    require(mode in ('first_arc','arc'),'selector')
    obs = first if mode=='first_arc' else second
    return coalition.SETS[coalition.select_geometry(obs)['arc']]


def costs(logs):
    stats = {}
    for scene,arms in logs.items():
        for mode,batch in arms.items():
            for i,r in enumerate(batch):
                detail = list(receipts.timing(r))
                trace = r['trace']
                if r['probe'] and trace[0]['t']!=r['probe']['t']:
                    trace = [r['probe']]+trace
                for packet,step,(kind,n,ms,late) in zip(r['paid'],trace,detail,strict=True):
                    label = kind if kind=='probe' else 'initial' if packet['q']-packet['t']>.1 else 'renew'
                    line = stats.setdefault(mode,{}).setdefault(label,
                        dict(calls=0,paid=0,max_ms=0.,late=[]))
                    line['calls'] += 1
                    line['paid'] += n
                    line['max_ms'] = max(ms,line['max_ms'])
                    if late:
                        line['late'].append([scene,i,packet['t'],packet['q'],ms,step['q'],
                                             packet['t']+ms/1000>step['q']])
    return stats


def run(out,folder,fresh,source,path,original):
    from . import delayed_scene as sim
    keys,_,rows = gain.bank(source)
    start,plan,jobs,states = bridge.prepare(folder,fresh)
    require(np.array_equal(plan['rows'],keys),'registration')
    ranking = json.loads(checked(path.read_bytes(),PIN))
    plans = schedule(rows,ranking)
    early = [pulse.earlier(job) for job in jobs]
    write(out/'schedule.json',dict(arms=plans,keys=keys.tolist()))
    logs = {}
    for scene in sim.BRANCHES:
        logs[scene] = {}
        for mode,arms in plans.items():
            batch = []
            for r,(kind,terminal) in enumerate(arms):
                def observe(t,cols):
                    return sim.read(keys[r,0],scene,t,cols)

                def choose(first,second):
                    return select(terminal,first,second)
                batch.append(pulse.run(jobs[r],states[r],early[r],kind,observe,selector=choose))
            logs[scene][mode] = batch
        print(scene,flush=True)
    bridge.d.dump(out/'replay.json',logs)
    write(out/'timing.json',receipts.summarize(logs))
    old = checked(original.read_bytes(),'71d214b16ad27d7d4fb8ff1bab20d1e2791ec89222870360b66d110d13912672')
    write(out/'deadlines.json',dict(c38=costs(json.loads(old)),c40=costs(logs)))
    bridge.ext.evaluate(out,start,plan,logs,sim)


if __name__=='__main__':
    run(*map(Path,sys.argv[1:]))

"""C38. Replay all decisions, granting each subscription from its own available data."""
from pathlib import Path
import json
import sys
import numpy as np

from . import bridge, coalition, pulse, receipts
from .window import require, checked, write
from .bridge import d


def subscriptions(entries, forecasts):
    early = forecasts['early']
    require([r['key'] for r in entries]==forecasts['keys'] and
            early==[i for i,r in enumerate(entries) if r['q']<.75],'gate order')
    policy = {'C24':('base',None),'C33':('recent',None)}
    policy.update({m:('recent',m) for m in coalition.MODES})
    result = {}
    for name,(kind,terminal) in policy.items():
        result[name] = [[kind,terminal] for _ in entries]
    for gate in ('H','E','physical','opposite_H','raw_H','raw_E','always'):
        terminal = gate.removeprefix('raw_') if gate!='always' else 'arc'
        pairs = [['recent',terminal] for _ in entries]
        for j,r in enumerate(early):
            if gate=='always':
                buy = True
            elif gate.startswith('raw_'):
                buy = entries[r]['risk'][terminal]>=.5
            else:
                buy = forecasts['results']['all_probe']['models'][gate]['predicted'][j]>.5
            if buy:
                pairs[r][0] = 'combo'
        result['joint_'+gate] = pairs
        if gate in ('H','E'):
            result['gate_'+gate+'_arc'] = [[x,'arc'] for x,_ in pairs]
            result['gate_'+gate+'_full'] = [[x,None] for x,_ in pairs]
    return result


def run(out,folder,fresh,source,parent,path,sha,weights,digest):
    keys,entries = coalition.bind(source,parent)
    start,plan,jobs,states = bridge.prepare(folder,fresh)
    require(np.array_equal(plan['rows'],keys),'registration')
    forecasts = json.loads(checked(path.read_bytes(),sha))
    models = json.loads(checked(weights.read_bytes(),digest))
    policy = subscriptions(entries,forecasts)
    early = [pulse.earlier(job) for job in jobs]
    write(out/'schedule.json',dict(arms=policy,keys=keys.tolist()))
    from . import delayed_scene as sim
    logs = {}
    for scene in sim.BRANCHES:
        logs[scene] = {}
        for mode,plans in policy.items():
            batch = []
            for r,(kind,terminal) in enumerate(plans):
                def observe(t,cols):
                    return sim.read(keys[r,0],scene,t,cols)

                def select(first,second):
                    fold = keys[r,0]//36
                    choice = coalition.decide(terminal,entries[r],first,second,models[fold])
                    return coalition.SETS[choice]
                rec = pulse.run(jobs[r],states[r],early[r],kind,observe,
                                selector=select if terminal is not None else None)
                batch.append(rec)
            logs[scene][mode] = batch
        print(scene,flush=True)
    d.dump(out/'replay.json',logs)
    write(out/'timing.json',receipts.summarize(logs))
    bridge.ext.evaluate(out,start,plan,logs,sim)


def rescore(out,folder,fresh,parent):
    from . import delayed_scene as sim
    start,plan,_,_ = bridge.prepare(folder,fresh)
    pins = {'replay.json':'71d214b16ad27d7d4fb8ff1bab20d1e2791ec89222870360b66d110d13912672',
            'schedule.json':'d47553b83f6e56b6876af474067f78072520d88df9578fbc7c330c6efdb60632'}
    for filename,digest in pins.items():
        with (out/filename).open('xb') as stream:
            stream.write(checked((parent/filename).read_bytes(),digest))
    schedule = json.loads((out/'schedule.json').read_bytes())
    logs = json.loads((out/'replay.json').read_bytes())
    require(np.array_equal(plan['rows'],schedule['keys']) and
            set(logs)==set(sim.BRANCHES) and
            all(set(g)==set(schedule['arms']) for g in logs.values()),'replay coverage')
    write(out/'timing.json',receipts.summarize(logs))
    bridge.ext.evaluate(out,start,plan,logs,sim)


if __name__=='__main__':
    if sys.argv[1]=='rescore':
        rescore(*map(Path,sys.argv[2:]))
    else:
        run(*map(Path,sys.argv[1:7]),sys.argv[7],Path(sys.argv[8]),sys.argv[9])

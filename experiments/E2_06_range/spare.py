"""D05 post hoc. Always pay for second points out of the surface slot budget."""
import csv
import json
import os
import platform
import sys
from time import perf_counter_ns

from representative import Path, datetime, timezone, now, sha, PIN, table, git
from field import Memory, CFG, D, advance, query, save, np, sense

RULES = ('last','oldest','spread')


def extras(previous, current, eye, rule, limit):
    """Inputs contain no empty placeholders. Previous includes last tick's extras."""
    slots = limit-len(current.cells)
    assert slots>=0
    if rule=='last' or not slots or not len(previous.cells):
        return np.empty(0,int)
    assert rule in ('oldest','spread')
    loc = np.searchsorted(current.cells,previous.cells)
    old = np.flatnonzero(loc < len(current.cells))
    old = old[previous.cells[old]==current.cells[loc[old]]]
    old = old[(np.sum((previous.xy[old]-eye)**2,axis=1)<=2.25**2)
              & (previous.ot[old]<current.ot[loc[old]])]
    distance = np.sum((previous.xy[old]-current.xy[loc[old]])**2,axis=1)
    distinct = distance>0
    old, distance = old[distinct], distance[distinct]
    ids = previous.cells[old]
    key = previous.ot[old] if rule=='oldest' else -distance
    order = np.lexsort((previous.ot[old],key,ids))
    _, first = np.unique(ids[order],return_index=True)
    pick = order[first]
    # Fixed across both rules: largest displacement wins a spare slot.
    return old[pick[np.lexsort((ids[pick],-distance[pick]))[:slots]]]


def replay(scans,rule):
    m,combined,history = Memory(),Memory(),[]
    for s in scans:
        start = perf_counter_ns()
        m,_ = advance(m,s,'WIDE',CFG['budget'])
        idx = extras(combined,m,s.eye,rule,CFG['budget'][1])
        out = Memory()
        out.free,out.ft = m.free,m.ft
        for key in ('cells','ot','xy'):
            setattr(out,key,np.concatenate((getattr(m,key),getattr(combined,key)[idx])))
        # Between updates every primary array must alias the only stored payload.
        n = len(m.cells)
        for key in ('cells','ot','xy'):
            shared = getattr(out,key)[:n]
            setattr(m,key,shared)
            assert not n or np.shares_memory(shared,getattr(out,key))
        assert m.free is out.free and m.ft is out.ft
        combined = out
        spare_count = len(idx)
        del idx
        ns = perf_counter_ns()-start
        payload = sum(x.nbytes for x in vars(combined).values())
        assert payload<=20544 and len(combined.cells)<=48
        assert len(set(combined.cells.tolist()))==len(m.cells)
        history.append(dict(t=s.tick,rule=rule,primary=m.digest(),snapshot=combined.digest(),
                            ns=ns,payload=payload,spare=spare_count,surface=len(combined.cells)))
    before = combined.digest()
    answers = {a:query(combined,a) for a in D}
    assert answers=={a:query(combined,a) for a in reversed(D)} and before==combined.digest()
    return answers,history

def run(root, out):
    manifest = root/'snapshot_manifest.json'
    assert sha(manifest)==PIN
    files = json.loads(manifest.read_text())['files']
    assert sha(root/'results.csv')==files['results.csv']
    for name in ['run.py','field.py','config.json']:
        assert sha(Path(__file__).parent/name)==files['code/experiments/E2_06_range/'+name]
    with (root/'results.csv').open() as f:
        original = {(r['episode'],int(r['angle'])):r for r in csv.DictReader(f)
                    if r['hint']=='-60' and r['policy']=='WIDE'}
    assert len(original)==3120
    events,rows = [],[]
    rules = RULES
    for i,episode in enumerate(sorted({e for e,a in original})):
        p = root/'raw'/episode/'frames.npz'
        assert sha(p)==files[str(p.relative_to(root))]
        with np.load(p) as data:
            frames = {k:data[k] for k in ('K','camera_to_world','depth','eye','valid','rgb')}
        frames['K'][:,0,2] = 48.
        scans = [sense({k:v[t] for k,v in frames.items()},t) for t in range(16)]
        baseline = None
        for rule in rules:
            result,history = replay(scans,rule)
            hashes = [e['primary'] for e in history]
            if rule=='last':
                baseline = hashes
            assert hashes == baseline
            events.extend(dict(episode=episode,**e) for e in history)
            for a,r in result.items():
                ref = original[episode,a]
                if rule=='last':
                    assert all(str(v if v is not None else '')==ref[k] for k,v in r.items())
                    assert history[-1]['snapshot']==ref['snapshot']
                assert str(r['missing'])==ref['missing']
                rows.append(dict(episode=episode,angle=a,rule=rule,truth=ref['truth'],
                                 reference=ref['reference'],base=ref['decision'],**r))
        if i%20==19:
            print(i+1,now(),flush=True)
    assert len(rows)==9360 and len(events)==11520
    table(out/'results.csv',rows)
    table(out/'events.csv',events)
    stats = {}
    for rule in rules:
        group = [r for r in rows if r['rule']==rule]
        danger = np.array([r['truth']=='PENETRATION' for r in group])
        passed = np.array([r['decision']=='PASS' for r in group])
        base = np.array([r['base']=='PASS' for r in group])
        trace = [e for e in events if e['rule']==rule]
        stats[rule] = dict(n=len(group),danger=int(danger.sum()),passed=int(passed.sum()),
            leaks=int((passed & danger).sum()),false_stop=int((~passed & ~danger).sum()),
            saved=int((base & ~passed & danger).sum()),introduced=int((~base & passed & danger).sum()),
            unknown=sum(r['decision']=='UNKNOWN' for r in group),
            extra_slots=sum(e['spare'] for e in trace),peak=max(e['payload'] for e in trace),median_write_ns=float(np.median([e['ns'] for e in trace])))
    save(out/'metrics.json',stats)
    print(stats)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('requires assertions')
    dest = Path('outputs/E2_06_D05')/datetime.now(timezone.utc).strftime('run_%Y%m%d_%H%M%S_%f')
    dest.mkdir(parents=True)
    print(dest,flush=True)
    meta = dict(start=now(),commit=git('rev-parse','HEAD'),status=git('status','-sb'),
                pid=os.getpid(),device='CPU',host=platform.node(),python=sys.version,
                numpy=np.__version__,command=sys.argv,source=PIN)
    save(dest/'environment_report.json',meta)
    run(Path(sys.argv[1]),dest)
    save(dest/'environment_report.json',dict(meta,end=now()))

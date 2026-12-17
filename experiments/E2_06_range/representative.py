"""Post hoc comparison. Freeze free updates and all spatial filters."""
import csv
import json
import os
import sys
import platform
from time import perf_counter_ns

from field import Memory, Scan, GRID, query, CFG, D, advance, sense, save, np
from pathlib import Path
from datetime import datetime, timezone
import hashlib
from revisit import git


def now():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def table(path,rows):
    with path.open("x") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)

PIN = '4c218f466756bd165b6bf59c9db48750eeea90262494b9290f540039ff63c526'


def choose(m, scan, rule):
    if rule == 'last':
        return scan
    _,old,new = np.intersect1d(m.cells,scan.cells,assume_unique=True,return_indices=True)
    keep = np.ones(len(scan.cells),bool)
    # Only veto replacements that would reach the merge and whose old
    # representative is still in the allowed region. Exact ties retain old.
    ok = (np.sum((m.xy[old]-scan.eye)**2,axis=1)<=2.25**2)
    if rule == 'central':
        center = GRID[m.cells[old]]
        ok &= np.sum((m.xy[old]-center)**2,axis=1)<=np.sum((scan.points[new]-center)**2,axis=1)
    else:
        assert rule=='first'
    keep[new[ok]] = False
    return Scan(scan.free,scan.cells[keep],scan.points[keep],scan.eye,scan.tick)


def replay(scans,rule):
    m = Memory()
    events = []
    for s in scans:
        start = perf_counter_ns()
        reduced = choose(m,s,rule)
        m,stats = advance(m,reduced,'WIDE',CFG['budget'])
        ns = perf_counter_ns()-start
        events.append(dict(t=s.tick,rule=rule,ns=ns,snapshot=m.digest(),**stats))
    before = m.digest()
    answers = {a:query(m,a) for a in D}
    assert answers=={a:query(m,a) for a in reversed(D)} and before==m.digest()
    return answers,events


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
    rules = ('last','first','central')
    for i,episode in enumerate(sorted({e for e,a in original})):
        p = root/'raw'/episode/'frames.npz'
        assert sha(p)==files[str(p.relative_to(root))]
        with np.load(p) as data:
            frames = {k:data[k] for k in ('K','camera_to_world','depth','eye','valid','rgb')}
        frames['K'][:,0,2] = 48.
        scans = [sense({k:v[t] for k,v in frames.items()},t) for t in range(16)]
        for rule in rules:
            result,history = replay(scans,rule)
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
            peak=max(e['payload'] for e in trace),median_write_ns=float(np.median([e['ns'] for e in trace])))
    save(out/'metrics.json',stats)
    print(stats)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('requires assertions')
    dest = Path('outputs/E2_06_D04')/datetime.now(timezone.utc).strftime('run_%Y%m%d_%H%M%S_%f')
    dest.mkdir(parents=True)
    print(dest,flush=True)
    meta = dict(start=now(),commit=git('rev-parse','HEAD'),status=git('status','-sb'),
                pid=os.getpid(),device='CPU',host=platform.node(),python=sys.version,
                numpy=np.__version__,command=sys.argv,source=PIN)
    save(dest/'environment_report.json',meta)
    run(Path(sys.argv[1]),dest)
    save(dest/'environment_report.json',dict(meta,end=now()))

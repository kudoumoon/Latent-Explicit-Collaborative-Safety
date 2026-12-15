"""E2.05-D09: post-hoc offline attribution of A16 decision changes. Never used in a policy."""
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import copy
import csv
import hashlib
import json
import platform
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'experiments/E2_05_keep'))
from revisit import INTENTS, Memory, compact, git, save, sense
from door import D, query, squared


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def witness(m,a):
    idx=int(squared(m.xy,D[a]).argmin())
    return int(m.cells[idx]),int(m.ot[idx]),m.xy[idx].tolist()


def intervene(first, last, angle):
    key, tick, xy = witness(first,angle)
    pos=np.flatnonzero(last.cells==key)
    record=dict(cell=key,old_t=tick,old_xy=xy,present=bool(pos.size),
                final_t=None,final_xy=None,restored=None)
    if len(pos):
        i=int(pos[0])
        isolated=copy.deepcopy(last)
        isolated.xy[i],isolated.ot[i]=xy,tick
        record.update(final_t=int(last.ot[i]),final_xy=last.xy[i].tolist(),
                      restored=query(isolated,angle)['decision'])
    return record


def diagnose(src):
    now=lambda:datetime.now(timezone.utc).isoformat()
    manifest=json.loads((src/'snapshot_manifest.json').read_text())
    assert __debug__ and sha(src/'snapshot_manifest.json')=='4e75d1303a51ef47a47bc3f1caa9ee56cb58ad841de12f40e306c73e1dd8e157'
    assert all(sha(src/key)==value for key,value in manifest['files'].items())
    out=Path('outputs/E2_05_D09')/datetime.now(timezone.utc).strftime('run_%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True)
    print(out,flush=True)
    env=dict(start=now(),device='CPU',python=sys.version,numpy=np.__version__,
             platform=platform.platform(),commit=git('rev-parse','HEAD'),status=git('status','-sb'))
    save(out/'config.json',dict(policy='A16',scope='all decision changes, posthoc',source=str(src),
                                snapshot=sha(src/'snapshot_manifest.json')))
    (out/'commands.txt').write_text('PYTHONPATH=src OPENBLAS_NUM_THREADS=1 python -B scripts/e205_rescan_diagnostic.py '+str(src)+'\n')
    records={}
    with (src/'results.csv').open() as f:
        for r in csv.DictReader(f):
            if r['policy']=='A16':
                k=r['episode'],int(r['hint']),int(r['angle'])
                records.setdefault(k,{})[int(r['t'])]=r
    assert len(records)==9360 and all(set(pair)=={15,24} for pair in records.values())
    changes={}
    for (e,h,a),pair in records.items():
        if pair[15]['decision']!=pair[24]['decision']:
            changes.setdefault(e,{}).setdefault(h,[]).append(a)
    rows,details=[],[]
    for episode,hints in changes.items():
        frames=dict(np.load(src/'raw'/episode/'frames.npz'))
        scans=[sense({k:v[t] for k,v in frames.items()},t) for t in range(25)]
        for hint,angles in hints.items():
            proposal=next(x for x in INTENTS if x[1]==hint)
            m=Memory()
            history={a:[] for a in angles}
            for t,scan in enumerate(scans):
                m.write(scan)
                next_m=compact(m,scan.eye,np.array([1.,0.]),proposal if t>=6 else (),'BOTH',(600,16))
                if t>=15:
                    for a in angles:
                        history[a].append(dict(t=t,merged=query(m,a),committed=query(next_m,a)))
                if t==15:
                    first=copy.deepcopy(next_m)
                m=next_m
            for a in angles:
                start,end=(records[episode,hint,a][t] for t in (15,24))
                assert first.digest()==start['snapshot'] and m.digest()==end['snapshot']
                assert query(first,a)['decision']==start['decision'] and query(m,a)['decision']==end['decision']
                probe=intervene(first,m,a)
                condition=(start['truth'],start['decision'],end['decision'])
                key=dict(episode=episode,hint=hint,angle=a)
                rows.append(dict(**key,truth=condition[0],before=condition[1],after=condition[2],
                                 reference=start['reference'],initial_gap=start['gap'],final_gap=end['gap'],
                                 missing15=start['missing'],missing24=end['missing'],**probe))
                details.append(dict(**key,steps=history[a]))
    assert len(rows)==sum(len(aa) for hh in changes.values() for aa in hh.values())
    with (out/'results.csv').open('x') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    counts=Counter((r['truth'],r['before'],r['after'],str(r['restored'])) for r in rows)
    save(out/'metrics.json',dict(all_pairs=len(records),unchanged=len(records)-len(rows),changed=len(rows),
        counts={'/'.join(k):v for k,v in counts.items()}))
    save(out/'traces.json',details)
    save(out/'checks.json',dict(complete=True,replayed_changed=len(rows),snapshot_matches=True))
    save(out/'environment_report.json',dict(env,end=now()))


if __name__=='__main__':
    diagnose(Path(sys.argv[1]))

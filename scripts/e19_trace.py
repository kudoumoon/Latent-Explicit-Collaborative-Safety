"""Post hoc diagnostic only. Run from repo root, PYTHONPATH=src."""
import csv
import hashlib
import json
from pathlib import Path
import sys
from datetime import datetime, timezone
import numpy as np
from wms.evidence import Memory,sense

run = Path(sys.argv[1])
manifest = hashlib.sha256((run/'snapshot_manifest.json').read_bytes()).hexdigest()
assert manifest == 'bff8886998f240fd5ba0f2363da30305fc712684ab7a7e24b84a82288e1e4181'
out = Path('outputs/E1_9_posthoc')/datetime.now(timezone.utc).strftime('run_%Y%m%d_%H%M%S_%f')
out.mkdir(parents=True)
print(out,flush=True)
(out/'config.json').write_text(json.dumps(dict(parent=str(run),snapshot_hash=manifest,
    note='Retrospective, no new confirmatory use of these pairs. Freeze early point sample for diagnostic comparison.')))
rows=[]
for item in csv.DictReader((run/'execution.csv').open()):
    if item['blocked']!='1':
        continue
    seed = item['seed']
    folder = run/'raw'/f'{seed}_1'
    frames = dict(np.load(folder/'frames.npz'))
    events = json.loads((folder/'events.json').read_text())
    mem = Memory()
    d,c = float(item['target_d']),float(item['center_y'])
    def witness(m):
        x,y = m.xy.T
        idx = (abs(x-d)<=.03)&(abs(y-c)<=.6)&(np.hypot(x-np.clip(x,-.15,.90),y)<.249)
        return set(m.cells[idx])
    for tick,event in enumerate(events):
        scan = sense({k:v[tick] for k,v in frames.items()},tick)
        mem.write(scan)
        assert mem.digest()==event['snapshot']
        if tick==11:
            initial=witness(mem)
            removed=set()
            replaced=set()
        if tick>11:
            removed.update(initial-set(mem.cells))
            replaced.update(initial.intersection(scan.cells))
    final=witness(mem)
    survivors=initial-replaced-removed
    assert survivors==set(mem.cells[mem.ot<=11]).intersection(final)
    rows.append(dict(seed=seed,t11=len(initial),removed=len(removed),rewritten=len(replaced),
                     final_same_cell=len(initial&final),original=len(survivors),final=len(final)))
with (out/'results.csv').open('x') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
summary={k:[sum(x[k] for x in rows),sum(x[k]>0 for x in rows)] for k in rows[0] if k!='seed'}
print(summary)
(out/'metrics.json').write_text(json.dumps(summary))

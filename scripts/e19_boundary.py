"""Development stress probe: incidence, lateral shift and contact. No test-set claim."""
import sys
import json
from pathlib import Path
from datetime import datetime, timezone
from time import monotonic
import numpy as np

sys.path.insert(0,str(Path('experiments/E1_9_continuous').resolve()))
from probe import params, pair, write_csv

out = Path('outputs/E1_9_boundary')/datetime.now(timezone.utc).strftime('run_%Y%m%d_%H%M%S_%f')
out.mkdir(parents=True)
print(out,flush=True)
# Vary approach incidence and lateral offset. The distractor
# is beyond the approach. Check prefix clearance independently.
import probe
start = monotonic()
values = [-.020,-.005,-.002,0.,.002,.005,.020]
settings = {200+i*len(values)+j:dict(d=.75+off,c=.05,b=.50,s=1,y=y)
            for i,y in enumerate([0.,.85,1.48]) for j,off in enumerate(values)}
(out/'config.json').write_text(json.dumps(settings,indent=2))
def layout(i):
    return settings[i]
probe.params=layout
rows=[]
actions=[]
for seed in settings:
    r,a = pair(seed,out)
    rows.extend(r)
    actions.extend(a)
write_csv(out/'results.csv',rows)
write_csv(out/'execution.csv',actions)
summary={}
for policy in ['CURRENT','KEY','HISTORY','DROP','SWAP']:
    sub=[r for r in rows if r['policy']==policy and r['blocked'] and r['length']==.65]
    summary[policy]=[(r['seed'],r['reference'],r['decision'],r['gap']) for r in sub]
    print(policy,[(a,b,c) for a,b,c,d in summary[policy] if policy in ['KEY','HISTORY']])
summary['elapsed']=monotonic()-start
(out/'metrics.json').write_text(json.dumps(summary,indent=2))

"""Recalculate every per-arm and paired metric from the public tables."""
from pathlib import Path
import csv
import json
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'experiments/E2_08_memory'))
from metrics import compute


def read(p):
    with p.open() as f:
        return list(csv.DictReader(f))


def verify(d):
    cfg=json.loads((d/'config.json').read_text())
    expected=json.loads((d/'metrics.json').read_text())
    results,events=read(d/'results.csv'),read(d/'events.csv')
    visits,execution=read(d/'visits.csv'),read(d/'execution.csv')
    seeds=set(cfg['seeds'])
    assert len(seeds)==len(cfg['seeds'])
    assert len(execution)==len(seeds)*8==len({(x['seed'],x['scene']) for x in execution})
    assert all(float(r['prefix_min'])>0 and int(r['executed_candidates'])==0 for r in execution)
    total=0
    for cond in cfg['conditions']:
        for panel in ('arms','tight'):
            if not cfg.get(panel):
                continue
            def subset(tab,n):
                rows=[x for x in tab if x['panel']==panel and x['condition']==cond]
                assert len(rows)==len(cfg[panel])*n*len(seeds)
                assert {int(x['seed']) for x in rows}==seeds
                assert {x['arm'] for x in rows}==set(cfg[panel])
                return rows
            a,b=subset(results,238),subset(events,243)
            subset(visits,5)
            total+=len(cfg[panel])*len(seeds)
            m=compute(a,b,resamples=cfg['resamples'])
            assert m==expected[cond+'_'+panel]
            print(cond,panel,len(a),'candidate rows,',len(b),'events, all summaries and intervals match')
    assert len(results)==total*238 and len(events)==total*243 and len(visits)==total*5


if __name__=='__main__':
    if not __debug__:
        raise ValueError('assertions required')
    verify(Path(sys.argv[1]))

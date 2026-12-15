"""Public-table check only. Private observation hashes require the full local gate."""
import csv
import hashlib
import json
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]


def load(p):
    return json.loads(p.read_text())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def verify(p, key):
    pins = load(ROOT/'docs'/('E2_06_'+key+'_pins.json'))
    assert sha(p/'snapshot_manifest.json')==pins['snapshot_hash']
    manifest = load(p/'snapshot_manifest.json')
    for path in ['results.csv','events.csv','metrics.json','checks.json','execution.csv','clusters.csv',
                 'cross.csv','design_review/v1.json','config.json','design.md','report.md']:
        assert sha(p/path)==manifest['files'][path]
    for path,h in pins['files'].items():
        assert sha(p/path)==h
    metrics = load(p/'metrics.json')
    with (p/'results.csv').open() as f:
        rows=list(csv.DictReader(f))
    assert len(rows)==load(p/'checks.json')['n_rows']
    groups={}
    for r in rows:
        k = (r['episode'],r.get('hint'),r['angle'])
        assert r['policy'] not in groups.setdefault(k,{})
        groups[k][r['policy']]=r
    assert len(groups)*len(load(p/'config.json')['policies'])==len(rows)
    for policy,summary in metrics.items():
        if policy=='hypotheses':
            continue
        for timing in ['early','late']:
            batch=[r for r in rows if r['policy']==policy and r['timing']==timing]
            a=summary[timing]
            passed=[r for r in batch if r['decision']=='PASS']
            danger=sum(r['truth']=='PENETRATION' for r in batch)
            leak=sum(r['truth']=='PENETRATION' for r in passed)
            counts=dict(n=len(batch),danger=danger,leak=leak,passed=len(passed),safe=len(batch)-danger,
                        false_stop=len(batch)-danger-len(passed)+leak,
                        unknown=sum(r['decision']=='UNKNOWN' for r in batch),
                        contact=sum(r['truth']=='CONTACT' for r in batch),
                        contact_pass=sum(r['truth']=='CONTACT' for r in passed),
                        query_ns=median(int(r['ns']) for r in batch))
            assert all(a[k]==v for k,v in counts.items())
    per_seed={}
    for (ep,hint,angle),values in groups.items():
        if key=='RANGE' and '_late_' in ep:
            continue
        a,b=('WIDE','H_WRITE') if key=='RANGE' else ('spread','last')
        r,s=values[a],values[b]
        assert r['reference']==s['reference']
        change=int(r['decision']=='PASS')-int(s['decision']=='PASS')
        c=per_seed.setdefault(ep.split('_')[0],[0,0,0,0])
        if r['truth']=='PENETRATION':
            c[0]+=change>0
            c[1]+=change<0
        else:
            c[2]+=change>0
            c[3]+=change<0
    with (p/'clusters.csv').open() as f:
        observed={r['seed']:int(r['event']) for r in csv.DictReader(f)}
    expected={seed:int(not new and (gain-stop>=4 if key=='RANGE' else saved>0 and not stop))
              for seed,(new,saved,gain,stop) in per_seed.items()}
    assert expected==observed and sum(expected.values())==metrics['hypotheses'][key]['hits']
    if key=='SPARE':
        with (p/'execution.csv').open() as f:
            targets={r['episode']:int(r['target']) for r in csv.DictReader(f)}
        spread=[r for r in rows if r['policy']=='spread']
        at_risk=[r for r in spread if r['truth']=='PENETRATION'
                 and abs(int(r['angle']))==targets[r['episode']]]
        assert len(at_risk)==400 and sum(r['decision']=='PASS' for r in at_risk)==124
        contact=[r for r in spread if r['truth']=='CONTACT']
        assert len(contact)==400 and sum(r['observed']=='CONTACT' for r in contact)==89
        assert sum(r['decision']=='PASS' for r in contact)==395
        failures={r['episode'].split('_')[0] for r in spread
                  if r['decision']=='PASS' and r['truth']=='PENETRATION'}
        assert len(failures)==70 and sum(expected[k] for k in failures)==24
    print(key,len(rows),'rows',sum(expected.values()),'/',len(expected),'matched')


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('requires assertions')
    verify(ROOT/'outputs/E2_06_R1/run_20261215_165134_727985','RANGE')
    verify(ROOT/'outputs/E2_06_R2/run_20261215_170408_613572','SPARE')

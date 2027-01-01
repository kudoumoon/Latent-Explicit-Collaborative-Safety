"""Verify the development census, or compact a full dynamic replay without ranking arms."""
import csv
import hashlib
import io
import json
from pathlib import Path
import sys

root = Path(__file__).parent/'results'
truth = ['PENETRATION','FREE','CONTACT']
decision = ['PASS','REJECT','UNKNOWN']
columns = ['scene','cap','arm','mode','total_columns']+[y+'_'+s for y in truth for s in decision]


def compact(full):
    buffer = io.StringIO()
    writer = csv.writer(buffer,lineterminator='\n')
    writer.writerow(columns)
    for scene, panel in full['scenes'].items():
        def emit(b, a, m, record):
            cells = [record['by_truth'][y][s] for y in truth for s in decision]
            if sum(cells) != 648:
                raise ValueError('dynamic denominator')
            writer.writerow([scene,b,a,m,record['total_columns'],*cells])
        for name in ['v3','c17','initial']:
            emit('',name,'',panel[name])
        for cap, methods in panel['routes'].items():
            for arm, readings in methods.items():
                for mode, receipt in readings.items():
                    emit(cap,arm,mode,receipt)
    return buffer.getvalue().encode()


def check():
    jobs = json.loads((root/'c23_jobs.json').read_bytes())
    pins = {k:v for j in jobs for k,v in j['sha256'].items()}
    for name in ('static.json','cache.json','v3.json','hy.json'):
        if hashlib.sha256((root/name).read_bytes()).hexdigest()!=pins[name]:
            raise ValueError(name)
    data = json.loads((root/'static.json').read_bytes())
    if len(data['implicit'])!=36 or len(data['system'])!=149:
        raise ValueError('incomplete arms')
    for arm, r in data['system'].items():
        if not (r['requests']==1008 and r['missed']+r['corrected']==28
                and r['free_pass']==568 and r['contact_pass']==44
                and r['pixels']==1024*r['purchased'] and r['unknown']==0):
            raise ValueError(arm)
    rows = list(csv.DictReader(io.StringIO((root/'dynamic.csv').read_text())))
    if len(rows)!=2169 or len({tuple(r[k] for k in columns[:4]) for r in rows})!=2169:
        raise ValueError('dynamic arms')
    for r in rows:
        if sum(int(r[k]) for k in columns[5:])!=648:
            raise ValueError('dynamic denominator')
        if r['cap'] and int(r['total_columns'])!=416*648+int(r['cap'])*189:
            raise ValueError('column cost')
    if len(sys.argv)>1:
        path = Path(sys.argv[1])
        if hashlib.sha256(path.read_bytes()).hexdigest()!=pins['dynamic.json']:
            raise ValueError('private replay digest')
        if compact(json.loads(path.read_bytes()))!=(root/'dynamic.csv').read_bytes():
            raise ValueError('compact replay')
    for fold, r in json.loads((root/'hy.json').read_bytes()).items():
        for a in ('geometry','hy','shifted'):
            arm = r[a]
            if (arm.get('missing')!=24 or arm['complete']!=4
                    or sum(arm.get(k,0) for k in ['tp','fn','fp','tn'])!=16):
                raise ValueError((fold,a))
    print('Verified C2/C3 development summaries')


if __name__=='__main__':
    check()

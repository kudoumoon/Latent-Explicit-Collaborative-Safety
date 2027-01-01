"""M83 aggregate paired comparisons. Python standard library only."""
from hashlib import sha256
from pathlib import Path
import json

from check_reference import RESULTS, data, receipt, lineage, require


def macro(diffs):
    count = len(diffs)
    require(count>1,'components')
    mean = sum(diffs)/count
    removed = [(sum(diffs)-v)/(count-1) for v in diffs]
    return [count,mean,min(removed),max(removed)]


def contrast(timed, arm):
    brier,time = [],[]
    for a,b in zip(timed['components'],arm['components'],strict=True):
        require(a[:2]==b[:2] and a[3]==b[3],'same components')
        brier.append(b[2]-a[2])
        if a[3]:
            time.append((b[4]-a[4])/a[3])
    return macro(brier),macro(time)


def main():
    p = data('ticklaw1')
    lineage(p,owner='fullowner1',core='scaledcore1',cache='scaleobs1',taps='taps1',inputs='expand1')
    r,t = receipt('ticklaw1'),receipt('test101')
    require(r['commit']==t['commit'] and t['tests']==[757,3167] and t['exit']==0,'regression')
    root = Path(__file__).resolve().parents[3]/'experiments/E4_68M_relations'
    for key,name in [('script','sweep_clock'),('formula','first_window')]:
        require(sha256((root/(name+'.py')).read_bytes()).hexdigest()==p[key],key)
    audit = json.loads((RESULTS/'M83_replay.json').read_bytes())
    require(r['hashes']['done.json']==audit['source'] and
            p['files']['window.npz']==r['hashes']['window.npz'],'replay')
    require([sum(v[k] for v in p['fits']) for k in ('n','observed','later')]==
            [5346*3,194*3,22*3],'training pool')
    require(len(p['fits'])==4 and all(len(r['fits'])==9 and
            all(d[1]<1.e-6 for d in r['fits'].values()) for r in p['fits']),'fits')
    timed = p['report']['timed']
    for key,m in p['report'].items():
        require(len(m['components'])==32 and sum(t[1] for t in m['components'])==162,'assets')
        require(abs(sum(t[1]*t[2] for t in m['components'])/162.-m['brier'])<1.e-10,'brier')
        require([m[k][0] for k in ('single','double','prior','wide','request')]==
                [190,41,231,22,37],'clock population')
        require(abs(m['prior'][1]-m['single'][1]-m['double'][1])<1.e-8 and
                abs(m['prior'][1]-sum(t[4] for t in m['components']))<1.e-8,'clock')
        require(m['history'][2]==349 and m['action'][2]==138,'contrast population')
        if key in audit['changes']:
            delta = [0]*5
            for h,j,c,act,fixed,contact,quiet,v,s,clock in audit['changes'][key]:
                require((v>=.5)!=(s>=.5) and 0.<clock<1.,'changed')
                idx = int(fixed) if act else 2 if fixed else 4 if contact else 3
                delta[idx] += 1 if s>=.5 else -1
            require([u-v for u,v in zip(timed['alarm'],m['alarm'])]==delta,'alarm transitions')
        print(key,*contrast(timed,m))
    print('M83 receipts reconciled')


def replay():
    job = data('clockpack1')
    lineage(job,parent='ticklaw1')
    r,t = receipt('clockpack1'),receipt('test102')
    require(t['exit']==0 and t['commit']==r['commit'] and t['tests']==[758,3168],'replay tests')
    code = Path(__file__).resolve().parents[3]/'experiments/E4_68M_relations/clock_replay.py'
    require(sha256(code.read_bytes()).hexdigest()==job['script'] and
            r['hashes']['preprocessing.npz']==job['files']['preprocessing.npz'],'supplement')
    require(len(job['shapes'])==8 and len(job['records'])==48,'replay count')
    for key in data('ticklaw1')['report']:
        rows = [x for x in job['records'] if x[1]==key]
        require([x[0] for x in rows]==list(range(4)) and sum(x[2] for x in rows)==5508*24
                and max(x[3] for x in rows)<1.e-10,'logits '+key)
    print('Clock supplement verified')


if __name__=='__main__':
    main()
    replay()

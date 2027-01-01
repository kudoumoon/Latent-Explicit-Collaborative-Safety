"""Reconcile M82 grouped receipts using the Python standard library."""
from hashlib import sha256
import json
from pathlib import Path

from check_reference import data, lineage, receipt, require, RESULTS


def deletion(rows):
    if len(rows)<2:
        return None
    effect = [total/n for _,n,total in rows]
    mean = sum(effect)/len(effect)
    loo = [(sum(effect)-v)/(len(effect)-1) for v in effect]
    return [len(rows),mean,min(loo),max(loo)]


def main():
    z = data('azimuth1')
    lineage(z,inputs='expand1',core='scaledcore1',cache='scaleobs1',taps='taps1')
    job,reg = receipt('azimuth1'),receipt('test99')
    require(job['commit']==reg['commit'] and reg['exit']==0 and reg['tests']==[750,3160],'tests')
    root = Path(__file__).resolve().parents[3]/'experiments/E4_68M_relations'
    for key,name in [('script','azimuth'),('formula','motion_field')]:
        require(sha256((root/(name+'.py')).read_bytes()).hexdigest()==z[key],key)
    audit = json.loads((RESULTS/'M82_replay.json').read_bytes())
    require(job['hashes']['done.json']==audit['source'] and
            job['hashes']['azimuth.npz']==z['files']['azimuth.npz'],'source')
    require(len(z['fits'])==12,'fold count')
    for j,r in enumerate(z['fits']):
        require((r['held'],r['fold'])==divmod(j,4) and r['sigma_min']>0., 'split')
        require(len(r['fits'])==9 and all(s[1]<1.e-6 for s in r['fits'].values()),'solver')
    for key,parts in z['report'].items():
        group = parts['all']
        info = audit['details'][key]
        metrics = group['methods']
        for field in ('total','joint_miss'):
            require(group[field]==[sum(x) for x in zip(*(parts[p][field] for p in
                    ('f3','extra','outside')))],'population')
        for method,arm in metrics.items():
            for field in ['history','same_end','action','difference']+([] if method=='dir' else
                    ['alarm','original','extra','both','one','quiet']):
                require(arm[field]==[sum(x) for x in zip(*(parts[p]['methods'][method][field]
                         for p in ('f3','extra','outside')))],(method,field))
        require(len(info['quiet'])==sum(group['joint_miss'][:2]),'quiet subset')
        require(len(info['changes'])==sum(group['added'])+sum(group['lost']),'alarm effect')
        print('panel',key,'joint minus control. Positive favors joint')
        for method,sets in info['components'].items():
            for field,target in [('action','action'),('history','same_end'),('brier','brier')]:
                rows = sets[field]
                if field=='brier':
                    diff = (metrics[method][field]-metrics['joint'][field])*sum(group['total'])
                else:
                    diff = metrics['joint'][target][0]-metrics[method][target][0]
                require(abs(sum(t[2] for t in rows)-diff)<1.e-8,field)
            print(method,*(deletion(sets[field]) for field in ('action','history','brier')))
    whole = z['report']['2']['all']
    require(whole['total']==[190,63,830,4404,21] and
            whole['methods']['joint']['history'][2]==349 and
            whole['methods']['joint']['both'][1]==20,'M24/M27')
    print('M82 receipts reconciled')


def sensitivity():
    old,new = data('azimuth1'),data('histmass1')
    lineage(new,parent='azimuth1',core='scaledcore1',cache='scaleobs1',taps='taps1',inputs='expand1')
    run = receipt('histmass1')
    regression = receipt('test100')
    require(regression['exit']==0 and regression['commit']==run['commit'] and
            regression['tests']==[752,3162], 'mass tests')
    root = Path(__file__).resolve().parents[3]/'experiments/E4_68M_relations'
    require(sha256((root/'history_mass.py').read_bytes()).hexdigest()==new['script'],'weight code')
    require(max(new['delta'].values())<1.e-4 and len(new['fits'])==12,'replay')
    for before,after in zip(old['fits'],new['fits'],strict=True):
        require(all(before[k]==after[k] for k in ['held','fold','positive','count']), 'matched rows')
        require(sum(after['distribution'])==before['histories'] and
                sum(j*n for j,n in enumerate(after['distribution']))==before['count'],'per history')
        require(len(after['fits'])==9 and all(v[1]<1.e-6 for v in after['fits'].values()),'weights')
    for key,d in new['report'].items():
        before = old['report'][key]['all']
        require(d['total']==before['total'] and d['joint_miss']==before['joint_miss'],'population')
        for name,arm in d['methods'].items():
            for rank in ['action','history','both','difference']:
                if rank in arm:
                    require(arm[rank][-1]==before['methods'][name][rank][-1],'denominator')
            if key=='2' and name!='dir':
                require(before['methods'][name]['alarm']==arm['alarm'],'33 per history')
    print('History weights reconciled')


if __name__=='__main__':
    main()
    sensitivity()

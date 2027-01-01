"""M87. Public audit of risk changes including previously correct predictions lost."""
from collections import Counter
from hashlib import sha256
from math import exp, log1p
from pathlib import Path
from statistics import mean
from check_reference import receipt, data, lineage, require
from check_event_overlap import macro, index, contrast


def scores(v,y):
    def prob(s):
        return 1/(1+exp(-s)) if s>=0 else exp(s)/(1+exp(s))
    return ([(prob(s)-t)**2 for s,t in zip(v,y,strict=True)],
            [max(s,0.)-t*s+log1p(exp(-abs(s))) for s,t in zip(v,y,strict=True)])


def analyze(p):
    parent = data('overlap1')
    table,keys = index(parent)
    r = p['rows']
    for k in r:
        require(r[k]==parent['rows'][k],k)
    group,y = r['component'],r['y']
    z = p['logits']
    old = z['original']
    require([b>=0 for b in old]==parent['rows']['m23_hy'],'M23 original')
    for k,logs in p['logs'].items():
        require(len(logs)==4,'fold count')
        for i,t in enumerate(logs):
            require(t['kept']==sum(b>=0 and t and f!=i for b,t,f in zip(old,y,r['fold'])),
                    'constraints')
            require(t['obj']<=t['start']+1.e-8 and max(t['station'],t['comp'])<1.e-5,'KKT')
            if k.startswith('constrained'):
                require(t['slack']>=-1.e-7 and t['lost']==0,'protection')
    ls = {name:scores(v,y) for name,v in z.items()}
    print('gate Brier, log, full errors and original requests (miss/free/contact), restore/loss')
    for name,v in z.items():
        pred = {k:row['m23_hy'] for k,row in table.items()}
        pred.update({k:s>=0 for s,k in zip(v,keys,strict=True)})
        def errs(original):
            count = Counter('miss' if table[k]['y'] else table[k]['type']
                            for k in pred if (not original or k[1]==0) and pred[k]!=table[k]['y'])
            return [count[cat] for cat in ('miss','free','contact')]
        hits = [keys[i] for i in range(len(y)) if y[i] and old[i]<0<=v[i]]
        lost = [keys[i] for i in range(len(y)) if y[i] and v[i]<0<=old[i]]
        print(name,*[round(mean(a),6) for a in ls[name]],errs(False),errs(True),len(hits),len(lost))
        if name in ('constrained_motion','offset_motion'):
            print('gain/loss',hits,lost)
            print('changed requests',[(k,round(old[i],5),round(v[i],5))
                  for i,k in enumerate(keys) if not k[1] and (old[i]>=0)!=(v[i]>=0)])
    for key,controls in [('constrained_motion',('original','replace_motion','offset_motion',
                                     'constrained_geometry','constrained_calibrate')),
                         ('constrained_full',('constrained_roll','constrained_exchange',
                                             'constrained_global_mean','constrained_motion'))]:
        print(key,[row['binding'] for row in p['logs'][key]])
        for control in controls:
            print(control,*[macro(contrast(a,b),group) for a,b in zip(ls[control],ls[key])])

if __name__=='__main__':
    p = data('protectlog1')
    lineage(p,parent='overlap1',model='pipeline1',integral='integral1')
    r,t = receipt('protectlog1'),receipt('test106')
    code = Path(__file__).resolve().parents[3]/'experiments/E4_68M_relations/protected_update.py'
    require(sha256(code.read_bytes()).hexdigest()==p['script'] and
            r['hashes']['update.npz']==p['files']['update.npz'],'fingerprint')
    require(t['exit']==0 and r['commit']==t['commit'] and t['tests']==[774,3184],'tests')
    analyze(p)

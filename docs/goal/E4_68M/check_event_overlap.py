"""M86 public development metrics and algebraic frozen-intervention checks."""
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
from math import log1p, exp
from statistics import mean
from check_reference import receipt, data, lineage, require


def macro(scores, group):
    table = defaultdict(list)
    for s,g in zip(scores,group,strict=True):
        table[g].append(s)
    values = [mean(x) for x in table.values()]
    n = len(values)
    loo = [(sum(values)-v)/(n-1) for v in values]
    return n, *[round(v,7) for v in (mean(values),min(loo),max(loo))]


def count(v):
    return [v[k] for k in ('active','dual','fixed','free','contact')]


def index(p):
    rows = p['rows']
    table = {}
    allrows = p['roster']
    for i,h in enumerate(allrows['ids']):
        for a in range(34):
            r = {k:(x[i] if k in ('ids','fold','component') else x[i][a]) for k,x in allrows.items()}
            r['type'] = ('dual' if r['fixed_block'] else 'active') if r['active_block'] else (
                         'fixed' if r['fixed_block'] else 'contact' if r['contact'] else 'free')
            table[h,a] = r
    keys = list(zip(rows['ids'],rows['action'],strict=True))
    require(keys == [k for k,r in table.items() if r['gate']], 'gating')
    require(all(not (r['gate'] and r['protect']) and (not r['protect'] or r['m23_hy'])
                for r in table.values()), 'existing protections')
    for i,k in enumerate(keys):
        require(all(table[k][field]==v[i] for field,v in rows.items() if field in table[k]),
                'matching roster')
    return table, keys


def contrast(x,y):
    return [a-b for a,b in zip(x,y,strict=True)]


def run(p):
    table,keys = index(p)
    rows = p['rows']
    f,g = rows['fold'],rows['component']
    y,draw = rows['y'],rows['draw']
    z = p['logits']
    target = z['joint']
    for i,r in enumerate(draw):
        d = p['params']['joint'][f[i]][-1]
        for j,o in enumerate(r):
            name = 'joint' if j==0 else 'frozen'+str(j-1)
            require(abs(z[name][i]-z['zero'][i]-d*(o-rows['joint_expected'][i]))<1.e-9,
                    'frozen intervention')
    print('columns: active, dual, fixed, free, contact')
    for label,items in [('all',table),('protected',[k for k,r in table.items() if r['protect']]),
                        ('gate',keys),('gate_request',[k for k in keys if k[1]==0])]:
        print(label,len(items),count(Counter(table[k]['type'] for k in items)))
    move = [u>v for u,v in zip(rows['joint_cap'],rows['joint_floor'])]
    print('room',sum(move),'draws changed',sum(any(t!=r[0] for t in r) for r in draw),
          'folds',p['logs']['joint'],'coef',[x[-1] for x in p['params']['joint']])
    print('no component opportunity',sorted(set(p['roster']['component'])-set(g)))
    def prob(x):
        return 1./(1.+exp(-x)) if x>=0 else exp(x)/(1.+exp(x))
    def loss(x):
        return ([(prob(v)-a)**2 for v,a in zip(x,y,strict=True)],
                [max(v,0.)-v*a+log1p(exp(-abs(v))) for v,a in zip(x,y,strict=True)])
    ls = {k:loss(v) for k,v in z.items()}
    for j in range(2):
        base = ls['joint_base'][j]
        gain = contrast(base, ls['joint'][j])
        for mode in ['shift','rand','frozen','zero']:
            if mode=='shift':
                other = contrast(ls['shift_base'][j],ls['shift'][j])
            elif mode=='zero':
                other = contrast(base,ls[mode][j])
            else:
                other = contrast(base,[mean(v) for v in zip(*(ls[mode+str(i)][j]
                                                             for i in range(32)),strict=True)])
            print('gain',j,mode,macro(gain,g),macro(contrast(gain,other),g))
    base = {k:r['m23_hy'] for k,r in table.items()}
    alerts = {name:{k:r[name] for k,r in table.items()}
              for name in ('m23_hy','m23_geometry','m23_shifted')}
    for name,v in z.items():
        if name.startswith(('rand','frozen')):
            continue
        alerts[name] = {**base, **{k:s>=0 for k,s in zip(keys,v,strict=True)}}
    for name,pred in alerts.items():
        gain = count(Counter(table[k]['type'] for k in table if pred[k] and not base[k]))
        drop = count(Counter(table[k]['type'] for k in table if base[k] and not pred[k]))
        def errors(req):
            return count(Counter(table[k]['type'] for k in table if
                          (not req or k[1]==0) and pred[k]!=table[k]['y']))
        print(name, [round(mean(v),6) for v in ls.get(name,[])],errors(False),errors(True),
              '+',gain,'-',drop)
    for name in ['joint_base','zero','m23_hy']:
        print('joint changes vs',name,[(k,table[k]['type'],int(alerts['joint'][k]))
              for k in keys if alerts['joint'][k]!=alerts[name][k]])
    print('unmovable changes vs base',sum(not move[i] and alerts['joint'][k]!=alerts['joint_base'][k]
                                           for i,k in enumerate(keys)))
    print('marginal opportunities',Counter((table[k]['type'],m) for m,k in zip(move,keys)))

if __name__ == '__main__':
    p = data('overlap1')
    lineage(p,model='pipeline1',fit='transfer1',density='density1',owner='fullowner1')
    r,t = receipt('overlap1'),receipt('test105')
    code = Path(__file__).resolve().parents[3]/'experiments/E4_68M_relations/support_overlap.py'
    require(sha256(code.read_bytes()).hexdigest()==p['script'] and
            r['hashes']['predictions.npz']==p['files']['predictions.npz'],'fingerprint')
    require(t['exit']==0 and r['commit']==t['commit'] and t['tests']==[770,3180],'tests')
    run(p)

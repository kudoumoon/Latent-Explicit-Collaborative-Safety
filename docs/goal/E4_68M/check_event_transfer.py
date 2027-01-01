"""M80 public replay, standard library only."""
from hashlib import sha256
from math import exp
from pathlib import Path
from statistics import mean
from check_reference import data, lineage, receipt, require
from check_event_field import close, summary
from check_event_direction import count


def ranking(pairs):
    delta = [a-b for a,b in pairs]
    return [sum(v>0. for v in delta),sum(v==0. for v in delta),len(delta)]


def section(p,name):
    other = name=='outside'
    histories = [[dict(zip(p['columns'],row)) for row in rows]
                 for rows,k in zip(p['roster'],p['outside']) if k==other]
    r = []
    for i,h in enumerate(histories):
        require(len(h)==34 and len(set(v['ids'] for v in h))==1,'history')
        for j,v in enumerate(h):
            v.update(active=v['active_block'],fixed=v['fixed_block'],act=j)
            if other:
                v['quiet'] = p['quiet'][i][j]
            r.append(v)
    size = count(r,lambda x:True)
    base = count(r,lambda x:x['baseline'])
    require(size==([94,17,450,2453,12] if other else [42,4,131,974,5]),'census')
    require(base==([88,17,169,60,4] if other else [40,4,87,39,2]),'M23')
    require(not any(x['act']==0 and x['active'] and not x['baseline'] for x in r),'request ceiling')
    print(name,'class',size,'base',base,'original',count(r,lambda x:x['act']==0),
          'base original',count(r,lambda x:x['act']==0 and x['baseline']))
    for tag in ('split','geometry'):
        print(tag,'U',sum(not v[tag+'_issued'] for v in r),
              'incomplete geometry',sum(v[tag+'_paths']<5 for v in r))
    if other:
        print('quiet',count(r,lambda v:v['quiet']))
        actions = [(h[a],h[b]) for h,length in zip(histories,p['length']) for a in range(2,34)
                   for b in range(2,34) if h[a]['active'] and not h[a]['fixed']
                   and not h[b]['active'] and not h[b]['fixed'] and abs(length[a]-length[b])<=1.e-6]
        swaps = [(histories[i][j],histories[k][j]) for i,k,j in p['history']]
        require(len(swaps)==180 and len(actions)==74 and all(x['active'] and not x['fixed']
                and not y['active'] and not y['fixed'] for x,y in swaps),'ranking')
    parts = {}
    for key,u in p['report'][name].items():
        def on(v):
            return v[key]>=0.
        def err(v):
            return (1./(1.+exp(-v[key]))-v['active'])**2
        for field,use in [('alarm',lambda v:True),('extra',lambda v:not v['baseline']),
                          ('joint_gap',lambda v:not (v['baseline'] or v['reference'])),
                          ('original',lambda v:v['act']==0),
                          ('extra_original',lambda v:v['act']==0 and not v['baseline'])]:
            require(count(r,lambda v:on(v) and use(v))==u[field],key+field)
        parts[key] = [mean(err(v) for v in r if v['component']==c) for c,_ in u['components']]
        close([v for c,v in u['components']]+[u['brier']],parts[key]+[mean(map(err,r))])
        if key!='plain':
            tag = key.split('_')[1]
            require(count(r,lambda v:on(v) and v[tag+'_issued'])==u['issued_alarm'],'issued')
        if other:
            require(count(r,lambda v:on(v) and v['quiet'])==u['quiet'],'quiet')
            for field,pairs in [('action',actions),('history',swaps)]:
                require(ranking([(x[key],y[key]) for x,y in pairs])==u[field],field)
        if 'on_only' in u:
            parent = key.rsplit('_',1)[0]
            require(count(r,lambda v:not on(v) and v[parent]>=0.)==u['on_only'] and
                    count(r,lambda v:on(v) and v[parent]<0.)==u['off_only'],'intervention')
        print(key,round(u['brier'],6),u['alarm'],u['extra'],u['extra_original'],
              *[u[k] for k in ['history','action','quiet','on_only','off_only'] if k in u])
    for key in ('direction_split','direction_geometry','repeat_split','repeat_geometry',
                'independent_split','independent_geometry'):
        for ctrl in ['plain','geometry_geometry','independent_geometry',key+'_off',key+'_roll',key+'_mean']:
            d = [a-b for a,b in zip(parts[key],parts[ctrl])]
            s = summary(d,range(len(d)))
            print(key,'minus',ctrl,*[round(s[j],7) for j in (1,3,5,6,7)])


def main():
    import json
    p = data('heldlaw2')
    raw = json.loads((Path(__file__).parent/'results/M80_replay.json').read_bytes())
    require(raw['source']==receipt('heldlaw2')['hashes']['done.json'],'replay input')
    for name in ('outside','extra'):
        panel = [(x,j) for rows,flag in zip(p['roster'],p['outside']) if flag==(name=='outside')
                 for j,x in enumerate(rows)]
        for key in p['report'][name]:
            ids = [[int(x[0]),j] for x,j in panel if x[p['columns'].index('active_block')]
                   and not x[p['columns'].index('baseline')] and x[p['columns'].index(key)]>=0.]
            require(ids==raw[name][key],'raw IDs')
    lineage(p,core='scaledcore1',cache='scaleobs1',parent='singlelaw1',
            split='wsplit1',joint='wjoint1',moment='moment1')
    failed = receipt('heldlaw1')
    require(failed['exit']==1 and 'done.json' not in failed['hashes'] and
            failed['commit']==receipt('test96')['commit'] and receipt('test96')['exit']==0,'failed attempt')
    t = receipt('test97')
    op = receipt('heldlaw2')
    require(t['commit']==op['commit'] and t['exit']==0,'tests')
    require(op['hashes']['transfer.npz']==p['files']['transfer.npz'],'artifact')
    src = Path(__file__).resolve().parents[3]/'experiments/E4_68M_relations/direction_transfer.py'
    require(sha256(src.read_bytes()).hexdigest()==p['script'],'code')
    require(len(p['roster'])==len(p['outside'])==123 and sum(p['outside'])==89,'scope')
    for name in ['outside','extra']:
        require(len(p['report'][name])==35,'arms')
        section(p,name)
    print('M80 public checks passed')


if __name__=='__main__':
    main()

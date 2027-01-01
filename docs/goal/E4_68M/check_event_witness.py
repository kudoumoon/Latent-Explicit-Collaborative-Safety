"""M75. Rebuild alarm, evidence and paired intervention results from public records."""
import json
from math import exp, log1p, isclose
from statistics import mean

from check_reference import RESULTS, data, receipt, require, lineage
from check_event_field import close, summary


def counts(rows, pick):
    out = [0]*5
    for row in rows:
        if pick(row):
            a, f, c = row[4:7]
            out[1 if a and f else 0 if a else 2 if f else 4 if c else 3] += 1
    return out


def verify(p, key):
    r = p['methods'][key]
    j = 10+p['order_methods'].index(key)
    rows = p['roster']
    require(counts(rows, lambda row: row[j]>=0.) == r['alarm'], key)
    require(counts(rows, lambda row: row[j]>=0. and not row[7]) == r['extra'], key)
    require(counts(rows, lambda row: row[j]>=0. and not row[7] and row[1] == 0) ==
            r['extra_request'], key)
    require(counts(rows, lambda row: row[j]>=0. and row[1] == 0) == r['request'], key)
    require(counts(rows, lambda row: row[j]>=0. and not (row[7] or row[8])) == r['pending'], key)
    if key == 'split':
        require(all(row[j] == row[9] for row in rows), 'frozen event')
    loss = [max(0., row[j])+log1p(exp(-abs(row[j])))-row[4]*row[j] for row in rows]
    br = [(1./(1.+exp(-row[j]))-row[4])**2 for row in rows]
    close([mean(loss), mean(br), mean(loss)+r['conditional']*96/1326],
          [r['nll'], r['brier'], r['joint_loss']])
    cases = p['fields'][key]
    require(len(cases) == 96 and len(r['within']) == 84, 'address counts')
    for case, (h, a, logit, u, top, source, truth) in zip(p['cases'], cases):
        row = rows[h*34+a]
        require(case[:2] == [h,a] == row[:2] and row[j] == logit and row[4] and 0.<=u<=1., 'case')
        require(source == ((top-780)%1560 if key in ('roll','shifted') else top), key)
    require(r['actual'] == sum(x[-1]==0 for x in cases), 'shadow')
    require(r['emitted'] == sum(x[-1]==0 and x[3]<.5 for x in cases), 'emit')
    require(r['joint'] == sum(x[-1]==0 and x[3]<.5 and x[2]>=0. for x in cases), 'joint')
    for label, has in [('located',True),('absent',False)]:
        part = [x for x,c in zip(cases,p['cases']) if (c[5]>0)==has]
        close([len(part),sum(x[2]>=0. for x in part),sum(x[3]<.5 for x in part),
               mean(x[3] for x in part)],r[label][:4])
    require(isclose(sum(x[7] for x in r['groups']), r['conditional']*96, abs_tol=1.e-8), 'mass')
    for group,n,positive,direct,hit,located,joint,ce,nll,brier in r['groups']:
        ids = [i for i,x in enumerate(rows) if x[2]==group]
        require(len(ids)==n*34 and sum(rows[i][4] for i in ids)==positive, 'group size')
        close([sum(loss[i] for i in ids),sum(br[i] for i in ids)], [nll,brier])
    swap = r['swaps']
    good = [(i,x) for i,x in enumerate(p['alt']) if x>=0]
    require(len(good) == 58 and sum(swap['negative_present']) == 55, 'contrast coverage')
    matches, action, exact = [], [], []
    for i,(h,a,k,b) in enumerate(p['pairs']):
        scores = [rows[h*34+a][j],rows[k*34+b][j]]
        close(scores,swap['before'][i])
        matches.append(scores[0]>scores[1])
        alt=p['alt'][i]
        if alt>=0:
            action.append(scores[0]>rows[h*34+alt][j])
            exact.append(scores[0]>=0. and max(scores[1],rows[h*34+alt][j],rows[k*34+alt][j])<0.)
    require(sum(matches)==swap['history'] and sum(action)==swap['action'] and
            sum(exact)==swap['exact'], 'two-way response')
    margins, group = [], []
    for t, (i,b) in enumerate(good):
        if swap['negative_present'][t]:
            (pa,na),(pb,nb)=swap['effects'][t]
            margins.append(pa-max(abs(na),abs(pb),abs(nb)))
            group.append(p['group'][i])
    close(summary(margins,group),swap['strict'])
    support = r['support']
    require(len(support['values']) == 90, key)
    if key != 'split':
        possible = sum(v>=0. and v+log1p(-c)<0. for h,a,v,c,d in support['values'])
        require(possible == support['possible'], 'ceiling')
        for j in (0,1):
            count = 0
            for before, after, fractions in zip(swap['before'], swap['after'], support['fractions']):
                low = before[0]+log1p(-fractions[j])
                count += before[0]>=0. and low<0.
                require(after[j][0]>=low-1.e-9, 'pair ceiling')
            require(count==support['possible_pairs'][j], 'pair count')
    return r

def main():
    p = data('wscore1')
    lineage(p, core='scaledcore1', site='site1')
    require(receipt('test88')['exit'] == 0 and receipt('test89')['exit'] == 0, 'tests')
    require(receipt('wscore1')['hashes']['witness.npz'] == p['files']['witness.npz'], 'score hash')
    require(len(p['roster']) == 1326 and len(p['cases']) == 96 and len(p['methods']) == 8, 'size')
    require(all(row[:2] == [i//34,i%34] for i,row in enumerate(p['roster'])), 'key order')
    require(counts(p['roster'], lambda x:True) == p['outcomes']['total'] ==
            [54,42,249,977,4], 'population')
    for k,i in [('baseline',7),('reference',8)]:
        require(counts(p['roster'],lambda x:x[i]) == p['outcomes'][k], k)
    missed = [row[:2]+row[7:9] for row in p['roster'] if row[4] and not all(row[7:9])]
    require(missed == [[10,0,0,0],[10,16,1,0],[10,22,0,1]], 'M23 HY and geometry overlap')
    arms = []
    for block,sha in p['pins'].items():
        job = 'w'+block+'1'
        q = data(job)
        require(sha == receipt(job)['hashes']['done.json'] and q['block']==block, job)
        require(receipt(job)['hashes']['distribution.npz'] == q['files']['distribution.npz'],job)
        lineage(q, core='scaledcore1',inputs='expand1',taps='taps1',site='site1',cache='scaleobs1')
        require(q['coverage']==[[30,71,6],[27,63,4],[30,77,2],[30,77,6]], job)
        for k,v in q['fits'].items():
            require(len(v)==4 and all(r[1]<1.e-6 for r in v), k)
            arms.append(k)
    require(len(arms)==7 and set(arms+['roll'])==set(p['methods']), 'fits')
    for k in p['methods']:
        r=verify(p,k)
        print(k, r['alarm'], r['request'], r['extra'], 'top/issued/joint',r['actual'],r['emitted'],r['joint'],
              'losses',*[round(r[j],6) for j in ['brier','nll','conditional','joint_loss']],
              'P vs N',round(mean(v[-1] for v in r['within']),4))
    replay = json.loads((RESULTS/'M75_replay.json').read_bytes())
    require([row[:2] for row in replay] == [[34,33], [34,35], [22,21], [22,23]], 'replay')
    s = p['methods']['joint']['swaps']
    for h,k,x,dp,dn in replay:
        i = p['pairs'].index([h,0,k,0])
        close([x,dp,dn], [s['before'][i][0], s['after'][i][0][0], s['after'][i][1][0]])
    print('M75 public checks passed')


if __name__ == '__main__':
    main()

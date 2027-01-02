"""Recompute paired C67 results from the sealed public prediction and scoring ledgers."""
import hashlib
import json
from pathlib import Path
from statistics import median

BASE = Path(__file__).resolve().parent/'results'
ROOT = Path(__file__).resolve().parents[3]


def read(name):
    return json.loads((BASE/(name+'.json')).read_bytes())


def require(condition):
    if not condition:
        raise ValueError('receipt mismatch')


def summarize():
    book = read('c67/labels')
    limits = read('c67/scope')
    require(hashlib.sha256((BASE/'c67/questions.json').read_bytes()).hexdigest()==book['sha256'])
    q = {x['i']:x for x in read('c67/questions')}
    y = {x['i']:x for x in book['rows']}
    before = {x['i']:x for x in read('c66/motion')}
    require(len(q)==16 and q.keys()==y.keys()==before.keys())
    block = {i for i in y if y[i]['truth']=='BLOCK'}
    require(len(block)==8 and all(i^1 not in block and i^2 not in block for i in block))
    for i, row in q.items():
        query = row['question']
        require(abs(row['old']['score']-before[i]['fields']['H']['risk'])<1e-12)
        require(query['anchor']==before[i]['static']['where'])
        require(query['tick']==before[i]['static']['when'])
        require(len(row['hashes'])==9)
        for tag, record in row['readings'].items():
            sites = record['sites']
            require(len(sites)==len(set(sites)) and len(sites)<=4)
            require(all(0<=j<1560 for j in sites))
            require(0 <= record['score'] <= 1+1e-12 and len(record['seed'])==3)
            require(len(sites)==len(record['history']))
            if tag in ('H', 'G', 'X', 'middle', 'end', 'local_sweep'):
                require(set(sites)<=set(query['sites']))
            if tag in ('H', 'G', 'X', 'global_at', 'wrong'):
                require(all(t==query['tick'] and f==24 for t, f, _ in record['history']))
            if i in block:
                require([v[0] for v in y[i]['nominations'][tag]]==sites)
        if i in block:
            require(y[i]['patch_count']<=y[i]['count'])
            require(y[i]['instance']==50000+y[i]['link'])
            current = limits[str(i)]
            require(current['best_id'] in query['sites'])
            require(y[i]['all_nearest']<=current['best_patch']<=min(
                a[2] for a in y[i]['nominations']['H']))
            print('scope', i, y[i]['owner_nearest'], current['best_on_part'])
            require([v[0] for v in y[i]['nominations']['C53']]==row['old']['sites'])
            require([v[0] for v in y[i]['nominations']['nearest']]==query['nearest'])
    def metrics(pred, threshold=.5):
        hits = {i for i in pred if pred[i]>=threshold}
        def rank(k):
            return (sum(pred[i]>pred[i^k] for i in block),
                    sum(pred[i]==pred[i^k] for i in block))
        return sorted(block-hits), sorted(hits-block), rank(1), rank(2)
    print('same-part cells / all scoped cells',
          sum(y[i]['patch_count'] for i in block), sum(len(q[i]['question']['sites']) for i in block))
    print('unmatched projection', [i for i in block if not y[i]['reprojected_owner']])
    print('query != end', [i for i in q if q[i]['question']['tick'] != 24])
    print('seed differences', [i for i in q if len(set(q[i]['readings']['H']['seed'])) > 1])
    hard = before[27]['fields']['H']['hard']
    require(hard==698 and any(a==hard and hit for a,hit,_ in y[27]['nominations']['H']))
    print('C53 hard source in #27',hard)
    print('misses, false, correct/tie same history, correct/tie same movement')
    for arm in [*q[20]['readings'], 'C53']:
        forecasts = {i:r['old'] if arm=='C53' else r['readings'][arm] for i, r in q.items()}
        print(arm, metrics({i:r['score'] for i,r in forecasts.items()}))
        if arm=='H':
            for seed in range(3):
                print('seed', seed, metrics({i:r['seed'][seed] for i,r in forecasts.items()}))
    print('C66 fixed, strict distance')
    for arm in ('G', 'H', 'X'):
        values = {i: -median(x['fixed'] for x in r['fields'][arm]['seeds']) for i,r in before.items()}
        import math
        print(arm, metrics(values, math.nextafter(-.199, math.inf)))
    print('part top1, top4, median closest distance mm, median on hits mm')
    for arm in y[min(block)]['nominations']:
        sites = {i:y[i]['nominations'][arm] for i in sorted(block)}
        top = [i for i,s in sites.items() if s and s[0][1]]
        hits = [i for i,s in sites.items() if any(v[1] for v in s)]
        distances = [min(v[2] for v in s) for s in sites.values() if s]
        valid = [min(v[2] for v in sites[i] if v[1]) for i in hits]
        print(arm, top, hits, len(distances), 1000*median(distances) if distances else None,
              1000*median(valid) if valid else None)
    print('i, tick, patch, H, G, global, anchor, part coverage')
    for i,r in q.items():
        print(i, r['question']['tick'], len(r['question']['sites']),
              *(round(r['readings'][k]['score'], 5) for k in ('H','G','global_sweep')),
              r['question']['anchor'], y[i].get('patch_count'), y[i].get('count'))


if __name__=='__main__':
    jobs = read('c67/jobs')
    for path, sha in jobs['sha256'].items():
        require(hashlib.sha256((ROOT/path).read_bytes()).hexdigest()==sha)
    require({r['tag']:r['exit'] for r in jobs['runs']}==
            dict(b_query=0, c_grade=1, c_suite=0, d_grade=0, e_grade=0))
    summarize()
    print('C67 receipts OK')

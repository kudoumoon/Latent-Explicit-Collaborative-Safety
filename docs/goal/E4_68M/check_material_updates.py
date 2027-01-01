"""Check M47–M49 public SHA256 chains, intervention tables and selection gates."""
from math import isclose
from statistics import mean

from check_reference import data, lineage, reconcile, require


def limits():
    p = data('addreffect1')
    lineage(p, combined='combined1', oldfit='alignedfit1', transfer='transfer1',
            density='density1', owner='fullowner1')
    v = {(int(h), int(a)): (int(y), int(pred)) for h,a,g,y,c,pred,lo,hi in p['variable']
         if lo < .5 <= hi}
    expected, wins, seen = 0, 0, set()
    for h, group in p['patterns'].items():
        keys = [(int(h), a) for a in group['columns']]
        seen.update(keys)
        base = [v[k][1] for k in keys]
        require(base in group['states'], 'original achievable')
        correct = {i for i,k in enumerate(keys) if v[k][0] == base[i]}
        best = max(sum(row[i] == v[k][0] for i,k in enumerate(keys))-len(correct)
                   for row in group['states'] if all(row[i] == base[i] for i in correct))
        expected += len(keys)-len(correct)
        wins += best
        require(best == group['max_fixes_no_loss'], 'shared endpoint bound')
    require(seen == set(v) and expected == p['individual'] and wins == p['shared_no_loss'],
            'bounds cover variable actions')
    print('M47 variable actions, individually correctable, jointly correctable', len(v), expected, wins)


def train(fit='matrelfit1', replay='matreplay1', score='matrelscore1'):
    f, r, p = data(fit), data(replay), data(score)
    lineage(f, oldfit='alignedfit1', fit='transfer1', prior='density1', site='site1', clock='clock2')
    lineage(r, training=fit, reference='combined1', transfer='transfer1', density='density1')
    lineage(p, training=fit, replay=replay, reference='combined1', owner='fullowner1', swaps='conswap1',
            clock='clock2', site='site1', model='pipeline1', oldfit='alignedfit1')
    reconcile(p['panels'])
    trained = [v for fold in f['fits'].values() for k,v in fold.items() if not k.endswith('_joint')]
    require(len(trained) == 36 and all(t['last'][0] <= t['first'][0]+1.e-10 for t in trained),
            'fit roster')
    require(len(r['names']) == len(set(r['names'])) == 33 and max(f['replay'].values()) <= 1.e-6,
            'methods')
    for name,m in p['material'].items():
        require(len(m['by_component']) == 11, 'component count')
        for row in list(m['by_component'].values())+[m['macro'],m['all']]:
            require(isclose(row['relative']+row['centroid'], row['absolute'], abs_tol=1.e-15),
                    'material error identity')
        require(sum(m[k]['histories'] for k in ('rotating','translation','static')) == 39,
                'motion partition')
        require(sum(p['locations'][name.replace('_joint','_mirror')+'_post']['top']) == 90,
                'first location')
    for name, row in p['primary'].items():
        a = p['material']['hy_relative']['by_component']
        b = p['material'][name]['by_component']
        diff = {k:a[k]['relative']-b[k]['relative'] for k in a}
        require(isclose(mean(diff.values()), row['delta'], abs_tol=1.e-15), 'macro')
        for k in a:
            require(isclose(mean(v for j,v in diff.items() if j != k), row['leave_one'][k],
                            abs_tol=1.e-15), 'leave one out')
        require(row['stable'] == (row['delta'] < 0 and max(row['leave_one'].values()) < 0),
                'strict selection gate')
    require(p['stable'] == all(t['stable'] for t in p['primary'].values()), 'joint gate')
    for key, item in p['changes'].items():
        a,b = key.split('__')
        for part in ('original','all'):
            table = p['panels']['all'][part]['methods']
            row = item['result']['all_'+part]
            for col, role in [('hit','danger'),('false_free','free'),('false_contact','contact')]:
                require(table[a][col]-table[b][col] == row['gained'][role]-row['lost'][role],
                        'paired totals')
    print('M48 robust relative position advantage', p['stable'])


def factorial(job='motionfac1'):
    p = data(job)
    lineage(p, oldfit='alignedfit1', oldscore='alignedscore1', transfer='transfer1', density='density1',
            site='site1', clock='clock2', owner='fullowner1', swaps='conswap1')
    require(len(p['reports']) == 36, 'intervention roster')
    for k,row in p['reports'].items():
        ties = row['tied_top']
        require(ties['all_right'] <= ties['chosen'] == row['all']['top'] <= ties['any_right'],
                'top tie scope')
        arm = k.split('_')[0]
        base = p['reports'][arm+'_native_original']
        for group, (n, hit, added, lost) in row['all']['counts'].items():
            require(hit == base['all']['counts'][group][1]+added-lost, 'baseline change')
            require(all(t == sum(row[j]['counts'][group][i] for j in ('original','stop','extra'))
                        for i,t in enumerate((n, hit, added, lost))), 'action partition')
    for key, changes in p['changes'].items():
        arm, law = key.split('_')
        for group, labels in p['bounds'][key]['background']['all'].items():
            require(labels <= p['bounds'][key]['certified']['all'][group] <=
                    p['bounds'][key]['possible']['all'][group] <=
                    p['bounds'][key]['unlimited']['all'][group], 'envelope')
        for name, values in changes.items():
            if name == 'interaction':
                continue
            a,b = [p['reports'][arm+'_'+mode+'_'+law]['all'] for mode in name.split('__')]
            diff = sum(a['counts'][k][1]-b['counts'][k][1] for k in a['counts'])
            require(diff == sum(2*v[2]-1 for v in values), 'factorial change')
    print('M49 arms and interventions', len(p['reports']))


if __name__ == '__main__':
    limits()
    train()
    factorial()

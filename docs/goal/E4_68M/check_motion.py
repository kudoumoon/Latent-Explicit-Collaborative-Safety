"""Public summary and provenance checks for M37 through M41. Standard library only."""
from check_reference import data, receipt, require, lineage


def transition(v, original, index):
    for k, sign in enumerate((-1, 1, 1)):
        require(v[index]['errors'][k] == original[index]['errors'][k]+sign*(
                v[index]['gained'][k]-v[index]['lost'][k]), 'alarm transition '+index)


def summary():
    grid, old = data('priorgrid1'), data('priorscore1')
    lineage(old, grid='priorgrid1', owner='fullowner1', sensor='fullraw1', model='pipeline1')
    require(grid['inputs'] == 2*grid['queries'] and grid['pixels'] == 9*grid['queries'],
            'shared queries')
    require(sum(row['points'] for row in grid['stats']['all'].values()) == grid['inputs'],
            'depth population')
    req = old['counts']['all_request']
    rows = old['requests']
    require(len(rows) == sum(req['history']) == len(set(v[0] for v in rows))
            and all(v[5] == v[6] == 1 and v[3] == v[4] == 0 for v in rows)
            and sum(v[2] for v in rows) == grid['stats']['original']['far']['points'],
            'contradicted original history')
    print('M37 original stale crossings and current action labels', req['all_pass'])
    print('M37 other candidates', old['counts']['all_alternatives']['all_pass'])
    fit, score = data('linkfit1'), data('linkscore1')
    lineage(score, training='linkfit1', sensor='transfer1')
    require(len(fit['fits']) == 4 and len(score['alerts']) == 15 and max(
            fit['replay'].values()) <= 1.e-6, 'M38 comparison')
    for name, v in score['alerts'].items():
        for region in ('all', 'request', 'remote', 'remote_request'):
            transition(v, score['alerts'][name.split('_')[0]+'_forced'], region)
        require(sum(v['top']) == 90, 'ranked candidates')
    print('M38 HY errors', {k: r['request']['errors'] for k, r in score['alerts'].items()
                            if k.startswith('hy_')})
    mix = data('relayfactor3')
    lineage(mix, fit='linkfit1', score='linkscore1', owner='fullowner1')
    require(max(mix['replay'].values()) <= 1.e-6, 'relay replay')
    for k, v in mix['reports'].items():
        if k != 'same_class_F3':
            transition(v, mix['reports']['direct'], 'request')
    for k, v in [('direct','direct'), ('pp','local'), ('rr','uniform')]:
        for region in ('all', 'request'):
            require(mix['reports'][k][region]['errors'] ==
                    score['alerts']['hy_'+v][region]['errors'], 'direct replay')
    print('M39 direct, neighbour, mixed binary bins', mix['tables']['request_danger']['alarm'])
    read = data('lastread1')
    lineage(read, model='pipeline1', transfer='transfer1', density='density1', owner='fullowner1')
    require(len(read['panel']) == 27 and max(read['replay'].values()) <= 1.e-6, 'combinations')
    for v in read['panel'].values():
        for region in ('all', 'request', 'remote', 'remote_request'):
            transition(v, read['panel']['geometry_geometry_geometry'], region)
    print('M40 selected requests', [(r['id'], r['hy']['pick']) for r in read['cases']])
    trial, results = data('insidepath2'), data('insidescore1')
    lineage(trial, model='pipeline1', transfer='transfer1', density='density1')
    lineage(results, experiment='insidepath2', owner='fullowner1', arm='armcheck1')
    require(trial['replay'] <= 1.e-6 and len(results['examples']) == 40, 'interventions')
    for name, method in results['methods'].items():
        for part, n in [('all_original', 72), ('all_full', 2448), ('remote_original', 48),
                        ('remote_full', 1632)]:
            panel = method[part]
            require(sum(panel[k]['ends'] for k in ('danger', 'free', 'contact')) == n*2,
                    'paired endpoints')
            groups = [panel[k] for k in ('flip', 'stable_legal', 'stable_danger')]
            require(sum(g['n'] for g in groups) == n, 'pair classes')
            for v in groups:
                require(sum(v['loss']) == v['broke'] and sum(v['gain']) == v['repaired']
                        and v['post'] <= v['correct']+v['repaired']-v['broke'] <= v['upper'],
                        'changes inside bounds')
        v = method['all_original']['flip']
        print('M41', name, v['correct'], (v['post'], v['upper']), 'out of', v['n'])
    for failed in ('relayfactor1', 'relayfactor2', 'insidepath1'):
        require(receipt(failed)['exit'] != 0, 'failed replay must be retained')
    print('Summary consistency only. No raw inference or deployment validation.')


if __name__ == '__main__':
    summary()

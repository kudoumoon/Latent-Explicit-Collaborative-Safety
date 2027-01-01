"""Check the archived M44 and M45 development rows without opening private data."""
from math import isclose
from check_reference import data, receipt, require, lineage, reconcile


def oracle():
    probe = data('turnprobe1')
    lineage(probe, oldfit='alignedfit1', oldscore='alignedscore1', owner='fullowner1',
            site='site1', clock='clock2', swaps='conswap1', transfer='transfer1', density='density1')
    rows = probe['reports']
    require(len(rows) == 30 and len(set(probe['rotating'])) == 16, 'rotation roster')
    for key, r in rows.items():
        root = key.rsplit('_', 1)[0]
        base = rows[root+'_mirror']
        for field, v in r['negative'].items():
            original = base['negative'][field]
            if field == 'mae_mm':
                require(isclose(v, original, rel_tol=0., abs_tol=1.e-12), 'negative distances')
            else:
                require(v == original, 'negative control')
        count = 0
        for role, (total, alarm, gain, loss) in r['all']['counts'].items():
            require(alarm == base['all']['counts'][role][1]+gain-loss, 'alarm count')
            count += gain+loss
            for j in range(4):
                require(sum(r[p]['counts'][role][j] for p in ('original','stop','extra'))
                        == r['all']['counts'][role][j], 'slot partition')
        require(len(r['changes']) == count, 'flips')
        for mode, scoped in (('global','active'),('back','reverse')):
            if key.endswith('_'+mode):
                for metric in ('mae_mm','hits','wrong'):
                    require(r['all'][metric] == rows[root+'_'+scoped]['all'][metric], 'scope')
    print('M44 true turns on active sites', rows['hy_joint_active']['changes'])
    return probe


def learned(probe):
    require(receipt('turnfit1')['exit'] == 1, 'original stop')
    fit, score = data('turnfit2'), data('turnscore1')
    lineage(fit, oldfit='alignedfit1', fit='transfer1', identity='trans1', density='density1')
    lineage(score, training='turnfit2', oldscore='alignedscore1', owner='fullowner1',
            clock='clock2', site='site1', swaps='conswap1')
    require(score['rotating'] == probe['rotating'] and max(fit['replay']) <= 1.e-6, 'replay')
    reconcile(score['panels'])
    for arm in ('geometry','hy','shifted'):
        covered = []
        for k in range(4):
            row = fit['fits'][f'{arm}_{k}']
            tr, te = map(set, (row['train'], row['apply']))
            require(tr == set(range(39))-te, 'fold roster')
            groups = score['components']
            require(not {groups[i] for i in te} & {groups[i] for i in tr}, 'component overlap')
            for key in ('full','separate'):
                trace = row[key]['trace']
                require(trace[-1][0] <= trace[0][0]+1.e-11, 'fit loss')
            covered.extend(te)
        require(sorted(covered) == list(range(162)), 'inference partition')
        ref = probe['reports'][arm+'_joint_mirror']
        require(isclose(ref['all']['mae_mm'],score['locations'][arm+'_mirror']['error_mm']),
                'mirror baseline')
    for key, item in score['changes'].items():
        rows = item['result']
        for part in ('all','original'):
            for direction in ('gained','lost'):
                for kind in ('danger','contact','free'):
                    def n(group):
                        return rows[group+'_'+part][direction][kind]
                    require(n('all') == n('f3')+n('other') and
                            n('f3') == n('rotating')+n('negative'), 'movement partition')
        require(sum(item['result']['all_all'][d][c] for d in ('gained','lost')
                    for c in ('danger','contact','free')) == len(item['changes']), 'flips')
        require(sum(score['locations'][key[4:]]['top']) == 90, 'nomination')
    print('M45 observed turns', score['changes']['own_hy_learned']['changes'])


if __name__ == '__main__':
    learned(oracle())

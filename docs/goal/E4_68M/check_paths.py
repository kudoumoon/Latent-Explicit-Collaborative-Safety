"""Verify the M42 and M43 development reports using only public receipts."""
from check_reference import data, receipt, require, lineage, reconcile


def verify():
    for name in ('contrast', 'coupling'):
        job = 'contrastfit1' if name == 'contrast' else 'coupling1'
        fit = data(job)
        score = data(name+'score1')
        lineage(fit, oldfit='alignedfit1', fit='transfer1', site='site1', clock='clock2')
        lineage(score, training=job, oldscore='alignedscore1', owner='fullowner1', swaps='conswap1')
        require(receipt(job)['commit'] == receipt(name+'score1')['commit'], 'version')
        reconcile(score['panels'])
        for key, r in score['locations'].items():
            require(sum(r['top']) == 90, 'nomination count')
            if name == 'contrast':
                v = score['interactions'][key]
                require(v['sign_n']+v['ambiguous'] == v['n'] == 65040 and
                        v['correct']+v['ties']+v['wrong'] == v['sign_n'] == 45912, 'direction')
                require(sum(t['correct'] for t in v['by_component'].values()) == v['correct'],
                        'group total')
            else:
                require(r['positive'] == 4702 and r['negative'] == 133137, 'support')
                total = r['positive']*r['brier_pos']+r['negative']*r['brier_neg']
                require(abs(total/(r['positive']+r['negative'])-r['brier']) < 1.e-12, 'Brier')
        for key, item in score['changes'].items():
            rows = item['result']
            for subset, v in rows.items():
                require(v['pairs'] == v['reversed']+v['silent']+v['both_alert']+v['both'],
                        'pair partition')
            require(len(item['changes']) == sum(sum(rows['all_all'][x].values())
                    for x in ('lost', 'gained')), 'changed actions')
        if name == 'contrast':
            require(max(fit['replay'].values()) == 0, 'M35 replay')
            print('M42 HY interaction flips', score['changes']['own_hy_interaction']['changes'])
        else:
            for arm, group in score['bounds'].items():
                for key, g in group.items():
                    pop, split = key.split('_')
                    panel = score['panels'][pop][split]
                    ref = panel['methods']['own_'+arm+'_independent']
                    for cls, metric in [('danger','miss'),('contact','false_contact'),
                                        ('free','false_free')]:
                        require(sum(g[k][cls] for k in ('never','always','variable')) ==
                                panel['population'][cls], 'envelope')
                        require(g['can_fix'][cls]+g['cannot_fix'][cls] ==
                                g['independent_errors'][cls] == ref[metric], 'error count')
            print('M43 HY independently correctable', score['bounds']['hy']['all_all']['can_fix'])


if __name__ == '__main__':
    verify()
